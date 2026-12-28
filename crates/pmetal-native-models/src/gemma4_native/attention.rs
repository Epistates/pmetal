use super::cache::LayerCache;
use super::weights::{LayerWeights, NativeWeights};
use crate::{InlineArray, RuntimeError, RuntimeResult};
use pmetal_runtime::compat::Dtype;
use pmetal_runtime::native_weight::LayerWeight;

/// One Gemma 4 layer's rotation, as both engines run it: the channels it
/// rotates, and for a partial (`proportional`) layer the `[head_dim / 2]`
/// period table `fast::rope` takes, `+inf` past the rotated pairs.
#[derive(Debug, Clone)]
pub struct Gemma4LayerRope {
    /// `rope_theta`.
    pub base: f32,
    /// `2 * int(partial_rotary_factor * head_dim / 2)`.
    pub rotated_dims: i32,
    /// The period table, when fewer than `head_dim` channels rotate.
    pub periods: Option<Vec<f32>>,
}

/// Resolve one layer's `rope_parameters` entry (`full_attention` or
/// `sliding_attention`) through [`pmetal_runtime::rope`].
///
/// Gemma 4 runs `default` (sliding layers) and `proportional` (global
/// layers: the exponent over the whole head, the tail at frequency 0).
/// Anything else, a `default` that is partial, or a proportional `factor`
/// is refused by name rather than rotated some other way.
pub fn gemma4_layer_rope(
    head_dim: i32,
    rope_type: Option<&str>,
    theta: f32,
    partial_rotary_factor: f32,
    factor: Option<f32>,
    is_full: bool,
) -> RuntimeResult<Gemma4LayerRope> {
    let rope_type = rope_type.unwrap_or(if is_full { "proportional" } else { "default" });
    let mut params = serde_json::json!({
        "rope_type": rope_type,
        "rope_theta": theta,
        "partial_rotary_factor": partial_rotary_factor,
    });
    if let Some(factor) = factor {
        params["factor"] = factor.into();
    }
    let rotary = pmetal_runtime::rope::Rotary::from_config(
        head_dim,
        pmetal_runtime::rope::RopeConfig {
            rope_parameters: Some(&params),
            ..pmetal_runtime::rope::RopeConfig::default()
        },
        theta as f64,
        1.0,
    )
    .map_err(|e| RuntimeError::Config(format!("Gemma 4 rope_parameters: {e}")))?;
    let rotated_dims =
        (2 * ((partial_rotary_factor * head_dim as f32) / 2.0) as i32).clamp(0, head_dim);
    match rotary.scaling {
        pmetal_runtime::rope::RopeScaling::Default if rotated_dims == head_dim => {}
        pmetal_runtime::rope::RopeScaling::Proportional { factor: 1.0 } => {}
        ref other => {
            return Err(RuntimeError::Config(format!(
                "Gemma 4 rope_parameters: rope_type {:?} with partial_rotary_factor \
             {partial_rotary_factor} and factor {factor:?} is not supported; Gemma 4 runs \
             \"default\" over the whole head and \"proportional\" without a factor",
                other.rope_type()
            )));
        }
    }
    let periods = (rotated_dims < head_dim).then(|| rotary.periods(0));
    Ok(Gemma4LayerRope {
        base: theta,
        rotated_dims,
        periods,
    })
}

pub(super) fn apply_gemma4_partial_rope(
    x: &InlineArray,
    head_dim: i32,
    rotated_dims: i32,
    base: f32,
    offset: i32,
    partial_freqs: Option<&InlineArray>,
) -> InlineArray {
    if rotated_dims == 0 {
        return x.clone();
    }
    if rotated_dims == head_dim {
        return x.rope(head_dim, false, base, 1.0, offset);
    }
    if let Some(freqs) = partial_freqs {
        return x.rope_with_freqs(head_dim, false, 1.0, offset, freqs);
    }

    let shape = x.shape();
    debug_assert_eq!(shape.len(), 4);
    let b = shape[0];
    let h = shape[1];
    let l = shape[2];
    let half = head_dim / 2;
    let rot_half = rotated_dims / 2;

    let left = x.slice(&[0, 0, 0, 0], &[b, h, l, half]);
    let right = x.slice(&[0, 0, 0, half], &[b, h, l, head_dim]);
    let left_rot = left.slice(&[0, 0, 0, 0], &[b, h, l, rot_half]);
    let right_rot = right.slice(&[0, 0, 0, 0], &[b, h, l, rot_half]);
    let rotated_input = left_rot.concatenate_2(&right_rot, -1);
    let effective_base = base.powf(rotated_dims as f32 / head_dim as f32);
    let rotated = rotated_input.rope(rotated_dims, false, effective_base, 1.0, offset);
    let new_left_rot = rotated.slice(&[0, 0, 0, 0], &[b, h, l, rot_half]);
    let new_right_rot = rotated.slice(&[0, 0, 0, rot_half], &[b, h, l, rotated_dims]);
    let left_tail = left.slice(&[0, 0, 0, rot_half], &[b, h, l, half]);
    let right_tail = right.slice(&[0, 0, 0, rot_half], &[b, h, l, half]);
    let new_left = new_left_rot.concatenate_2(&left_tail, -1);
    let new_right = new_right_rot.concatenate_2(&right_tail, -1);
    new_left.concatenate_2(&new_right, -1)
}

/// Which keys each query of a sliding-window layer may attend to: a boolean
/// `[1, 1, query_len, key_len]` that is true where the key's absolute position
/// is no later than the query's and less than `window` behind it.
///
/// The queries sit at absolute positions `query_start..query_start + query_len`
/// and the keys at `key_start..key_start + key_len`, so a pass can hand
/// attention only the slice of the cache its window reaches.
pub(super) fn sliding_window_mask(
    query_start: i32,
    query_len: i32,
    key_start: i32,
    key_len: i32,
    window: i32,
) -> InlineArray {
    let int32 = Dtype::Int32.as_i32();
    let queries = InlineArray::arange(query_len, int32)
        .add(&InlineArray::from_i32(query_start))
        .reshape(&[query_len, 1]);
    let keys = InlineArray::arange(key_len, int32)
        .add(&InlineArray::from_i32(key_start))
        .reshape(&[1, key_len]);
    let not_after = keys.less_equal(&queries);
    let within = keys.greater(&queries.subtract(&InlineArray::from_i32(window)));
    pmetal_runtime::compat::ops::logical_and(&not_after, &within)
        .reshape(&[1, 1, query_len, key_len])
}

/// Gemma 4 uses one sliding window across the stack. All layers of a pass
/// attend to the same absolute key range after trimming, even if their
/// backing caches have different starting positions. Keep one lazy MLX mask
/// per pass, shared by projected and KV-sharing layers alike.
pub(super) struct PrefillAttention {
    pub(super) offset: i32,
    sliding: std::cell::OnceCell<(i32, i32, InlineArray)>,
}

impl PrefillAttention {
    pub(super) fn new(offset: i32) -> Self {
        Self {
            offset,
            sliding: std::cell::OnceCell::new(),
        }
    }

    pub(super) fn sliding_mask(&self, len: i32, window: i32) -> &InlineArray {
        let (cached_len, cached_window, mask) = self.sliding.get_or_init(|| {
            let first = (self.offset - window + 1).max(0);
            let keys = self.offset + len - first;
            (
                len,
                window,
                sliding_window_mask(self.offset, len, first, keys, window),
            )
        });
        assert_eq!(
            (*cached_len, *cached_window),
            (len, window),
            "inconsistent Gemma 4 sliding geometry within one pass"
        );
        mask
    }
}

/// Causal attention of `queries` (`[B, H, S, D]`, at absolute positions
/// `prev..prev + S`) over `keys` and `values`, which hold the absolute
/// positions from `key_start` up to `prev + S`, with `window` limiting how far
/// back a sliding layer reaches.
///
/// A full layer takes MLX's causal mode over all of its keys (`key_start` 0).
/// A sliding layer slices to the keys its first query's window reaches and
/// masks the rest, so a pass over a long prompt attends `window + S` keys per
/// query instead of all `prev + S`; a mask handed to the fused kernel is
/// evaluated over every key it is given, not skipped by block as causal mode
/// is.
pub(super) fn prefill_attention(
    queries: &InlineArray,
    keys: &InlineArray,
    values: &InlineArray,
    pass: &PrefillAttention,
    key_start: i32,
    window: Option<i32>,
) -> InlineArray {
    let (b, kv_heads, len, head_dim) = (keys.dim(0), keys.dim(1), keys.dim(2), keys.dim(3));
    let s = queries.dim(2);
    let prev = pass.offset;
    let next = key_start + len;
    debug_assert_eq!(next, prev + s, "the keys end where this pass ends");
    // Query `prev` reaches back `window - 1` keys; later queries reach later
    // keys.
    let first = window.map_or(key_start, |w| (prev - w + 1).max(0));
    debug_assert!(
        first >= key_start,
        "the keys start before the window's reach"
    );
    let slice = |a: &InlineArray| {
        if first == key_start {
            a.clone()
        } else {
            a.slice(&[0, 0, first - key_start, 0], &[b, kv_heads, len, head_dim])
        }
    };
    match window {
        // Some query's window leaves out a key the causal mask would allow.
        // (When the window covers everything up to the last query, it is the
        // causal mask.)
        Some(window) if prev + s > window => {
            let mask = pass.sliding_mask(s, window);
            queries.sdpa_with_mask(&slice(keys), &slice(values), 1.0, Some(mask))
        }
        _ => pmetal_runtime::decode::sdpa_causal_like_mlx(queries, keys, values, 1.0, s),
    }
}

pub(super) fn compute_per_layer_inputs(
    weights: &NativeWeights,
    input_ids: &InlineArray,
    inputs_embeds: &InlineArray,
) -> Option<InlineArray> {
    let ple = weights.per_layer_inputs.as_ref()?;
    let per_layer_dim = weights.config.per_layer_input_dim();
    let safe_token_ids = if ple.vocab_size == weights.config.vocab_size {
        input_ids.clone()
    } else {
        let ge_zero = input_ids.greater_equal(&InlineArray::from_i32(0));
        let lt_vocab = input_ids.less(&InlineArray::from_i32(ple.vocab_size));
        let mask = pmetal_runtime::compat::ops::logical_and(&ge_zero, &lt_vocab);
        mask.where_cond(input_ids, &input_ids.zeros_like())
    };
    let per_layer_embeds = ple
        .embed_w
        .lookup(&safe_token_ids)
        .multiply(&ple.embed_scale_scalar)
        .reshape(&[
            input_ids.dim(0),
            input_ids.dim(1),
            weights.config.num_hidden_layers,
            per_layer_dim,
        ]);
    let projection = ple
        .projection_w
        .matmul_from(inputs_embeds)
        .multiply(&ple.projection_scale_scalar)
        .reshape(&[
            input_ids.dim(0),
            input_ids.dim(1),
            weights.config.num_hidden_layers,
            per_layer_dim,
        ])
        .rms_norm(Some(&ple.projection_norm_w), weights.config.rms_norm_eps);
    Some(
        projection
            .add(&per_layer_embeds)
            .multiply(&ple.input_scale_scalar),
    )
}

pub(super) fn layer_per_input(per_layer_inputs: &InlineArray, layer_idx: usize) -> InlineArray {
    let b = per_layer_inputs.dim(0);
    let s = per_layer_inputs.dim(1);
    let d = per_layer_inputs.dim(3);
    per_layer_inputs
        .slice(
            &[0, 0, layer_idx as i32, 0],
            &[b, s, layer_idx as i32 + 1, d],
        )
        .squeeze(2)
}

pub(super) fn apply_per_layer_input_block(
    hidden: &InlineArray,
    layer: &LayerWeights,
    layer_per_input: &InlineArray,
    eps: f32,
) -> InlineArray {
    let Some(ple) = layer.per_layer_gate.as_ref() else {
        return hidden.clone();
    };
    if hidden.dim(1) == 1 {
        return InlineArray::compiled_gemma4_per_layer_input_block(
            hidden,
            layer_per_input,
            &ple.gate_w,
            &ple.projection_w,
            &ple.post_norm_w,
            eps,
        );
    }
    let residual = hidden.clone();
    let gate = ple.gate_w.matmul_from(hidden);
    // `gelu(gate) * layer_input`, in the gate's dtype: `gelu_approx` builds
    // its polynomial from f32 scalars, which promoted a bf16 residual stream
    // to f32 at the first layer with per-layer inputs and kept it there for
    // the rest of every multi-token pass.
    let projected = ple
        .projection_w
        .matmul_from(&InlineArray::fused_geglu_tanh(&gate, layer_per_input))
        .rms_norm(Some(&ple.post_norm_w), eps);
    residual.add(&projected)
}

pub(super) fn shared_kv_attention_forward(
    hidden: &InlineArray,
    layer: &LayerWeights,
    source_cache: &LayerCache,
    pass: &PrefillAttention,
    eps: f32,
) -> InlineArray {
    let b = hidden.dim(0);
    let s = hidden.dim(1);
    let cache_len = source_cache.offset as i32;
    let rope_offset = pass.offset;
    if s == 1 {
        return InlineArray::compiled_gemma4_shared_attn_decode(
            hidden,
            &layer.input_norm_w,
            &layer.q_w,
            &layer.o_w,
            &layer.q_norm_w,
            &layer.post_attn_norm_w,
            layer.rope_freqs.as_ref(),
            source_cache
                .keys
                .as_ref()
                .expect("Gemma 4 native: missing shared KV source keys"),
            source_cache
                .values
                .as_ref()
                .expect("Gemma 4 native: missing shared KV source values"),
            cache_len,
            rope_offset,
            source_cache.base as i32,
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
    }
    // The source's keys from its `base` to this pass's end.
    let filled = source_cache.filled();
    let source_keys = source_cache
        .keys
        .as_ref()
        .expect("Gemma 4 native: missing shared KV source keys")
        .slice(
            &[0, 0, 0, 0],
            &[b, layer.n_kv_heads, filled, layer.head_dim],
        );
    let source_values = source_cache
        .values
        .as_ref()
        .expect("Gemma 4 native: missing shared KV source values")
        .slice(
            &[0, 0, 0, 0],
            &[b, layer.n_kv_heads, filled, layer.head_dim],
        );

    let normed = hidden.rms_norm(Some(&layer.input_norm_w), eps);
    let queries = layer
        .q_w
        .matmul_from(&normed)
        .reshape(&[b, s, layer.n_heads, layer.head_dim])
        .rms_norm(Some(&layer.q_norm_w), eps)
        .transpose_axes(&[0, 2, 1, 3]);
    let queries = apply_gemma4_partial_rope(
        &queries,
        layer.head_dim,
        layer.rope_dims,
        layer.rope_base,
        rope_offset,
        layer.rope_freqs.as_ref(),
    );

    let attn_out = prefill_attention(
        &queries,
        &source_keys,
        &source_values,
        pass,
        source_cache.base as i32,
        layer.sliding_window,
    );

    layer
        .o_w
        .matmul_from(&attn_out.transpose_axes(&[0, 2, 1, 3]).reshape(&[
            b,
            s,
            layer.n_heads * layer.head_dim,
        ]))
        .rms_norm(Some(&layer.post_attn_norm_w), eps)
}

/// A layer that projects its own keys and values, attending over a pass of
/// more than one token (a prefill chunk, a verified draft block): input norm,
/// projections, per-head norms, RoPE, the cache write, attention, the output
/// projection and the post-attention norm. `rope_offset` is the number of
/// tokens the cache already holds.
///
/// This is what `compiled_gemma4_attn_block` computes, per op. That block is
/// traced per cache length and prefill shape, so every prompt of a new length
/// compiled and kept a graph for good, and it scatters the new rows with
/// `put_along_axis` and masks over the whole cache; here the write is a slice
/// update and attention sees only the keys in its reach ([`prefill_attention`]).
/// A single token goes through the compiled block, whose shape is fixed for the
/// length of a decode.
#[allow(clippy::too_many_arguments)]
pub(super) fn projected_attention_multi(
    hidden: &InlineArray,
    layer: &LayerWeights,
    k_w: &LayerWeight,
    k_norm_w: &InlineArray,
    v_w: Option<&LayerWeight>,
    layer_cache: &mut LayerCache,
    pass: &PrefillAttention,
    dtype: i32,
    eps: f32,
) -> InlineArray {
    let (b, s) = (hidden.dim(0), hidden.dim(1));
    let (n_heads, n_kv, head_dim) = (layer.n_heads, layer.n_kv_heads, layer.head_dim);
    let rope_offset = pass.offset;
    let next = rope_offset + s;

    let normed = hidden.rms_norm(Some(&layer.input_norm_w), eps);
    let queries = layer
        .q_w
        .matmul_from(&normed)
        .reshape(&[b, s, n_heads, head_dim])
        .rms_norm(Some(&layer.q_norm_w), eps)
        .transpose_axes(&[0, 2, 1, 3]);
    let raw_keys = k_w.matmul_from(&normed);
    // `attention_k_eq_v`: the values are the raw key projection, before k_norm.
    let raw_values = match v_w {
        Some(v_w) => v_w.matmul_from(&normed),
        None => raw_keys.clone(),
    };
    let keys = raw_keys
        .reshape(&[b, s, n_kv, head_dim])
        .rms_norm(Some(k_norm_w), eps)
        .transpose_axes(&[0, 2, 1, 3]);
    let values = raw_values
        .reshape(&[b, s, n_kv, head_dim])
        .rms_norm(None, eps)
        .transpose_axes(&[0, 2, 1, 3]);

    let rotate = |x: &InlineArray| {
        apply_gemma4_partial_rope(
            x,
            head_dim,
            layer.rope_dims,
            layer.rope_base,
            rope_offset,
            layer.rope_freqs.as_ref(),
        )
    };
    let (queries, keys) = (rotate(&queries), rotate(&keys));
    // The cache holds the model's dtype whatever a pass computed in: keys and
    // values written in f32 would be read as f32 by every decode step.
    let (keys, values) = (keys.as_dtype(dtype), values.as_dtype(dtype));

    // The keys this pass attends over, and the absolute position of the first.
    let (attended_keys, attended_values, key_start) = match layer.sliding_window {
        // A sliding layer reaches back `window - 1` keys from this pass's
        // first query: the tail of what it holds, then the new keys. The
        // cache keeps exactly those, so it holds a window and a pass, not the
        // prompt.
        Some(window) => {
            let first = (rope_offset - window + 1).max(0);
            let base = layer_cache.base as i32;
            let reach = |old: Option<InlineArray>, new: &InlineArray| match old {
                Some(old) if rope_offset > first => old
                    .slice(
                        &[0, 0, first - base, 0],
                        &[b, n_kv, rope_offset - base, head_dim],
                    )
                    .kv_cache_append(new, 2),
                _ => new.clone(),
            };
            let all_keys = reach(layer_cache.keys.take(), &keys);
            let all_values = reach(layer_cache.values.take(), &values);
            layer_cache.keys = Some(all_keys.clone());
            layer_cache.values = Some(all_values.clone());
            layer_cache.base = first as usize;
            (all_keys, all_values, first)
        }
        // A full layer writes the pass after what it holds and attends over
        // all of it.
        None => {
            layer_cache.make_room(b, n_kv, head_dim, s, dtype);
            let (start, stop) = ([0, 0, rope_offset, 0], [b, n_kv, next, head_dim]);
            let all_keys = layer_cache
                .keys
                .take()
                .expect("make_room allocated the keys")
                .slice_set(&keys, &start, &stop);
            let all_values = layer_cache
                .values
                .take()
                .expect("make_room allocated the values")
                .slice_set(&values, &start, &stop);
            let valid = |a: &InlineArray| a.slice(&[0, 0, 0, 0], &stop);
            let attended = (valid(&all_keys), valid(&all_values), 0);
            layer_cache.keys = Some(all_keys);
            layer_cache.values = Some(all_values);
            attended
        }
    };
    layer_cache.offset = next as usize;

    let attended = prefill_attention(
        &queries,
        &attended_keys,
        &attended_values,
        pass,
        key_start,
        layer.sliding_window,
    );

    layer
        .o_w
        .matmul_from(
            &attended
                .transpose_axes(&[0, 2, 1, 3])
                .reshape(&[b, s, n_heads * head_dim]),
        )
        .rms_norm(Some(&layer.post_attn_norm_w), eps)
}
