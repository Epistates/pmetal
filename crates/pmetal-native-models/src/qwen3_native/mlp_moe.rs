//! Feed-forward + GDN path: dense SwiGLU, SwitchGLU MoE (with shared expert),
//! and the Gated Delta Network step shared across Qwen3-5 / Qwen3-Next.

use pmetal_runtime::InlineArray;

use super::cache::GdnCache;
use super::family::{GdnGateActivation, gdn_qk_rms_norm_eps};
use super::speculative::{GdnReplay, GdnTreeReplay};
use super::weights::LayerWeights;

// ============================================================================
// Dense MLP forward
// ============================================================================

#[inline(always)]
pub(super) fn dense_mlp_forward(lw: &LayerWeights, mlp_in: &InlineArray) -> InlineArray {
    let gate_w = lw
        .mlp_gate_w
        .as_ref()
        .expect("invariant: dense MLP layer loads mlp_gate_w");
    let up_w = lw
        .mlp_up_w
        .as_ref()
        .expect("invariant: dense MLP layer loads mlp_up_w");
    let down_w = lw
        .mlp_down_w
        .as_ref()
        .expect("invariant: dense MLP layer loads mlp_down_w");
    let s = mlp_in.dim(0) * mlp_in.dim(1);
    if (1..=8).contains(&s) && pmetal_runtime::decode::compiled_decode_enabled() {
        return InlineArray::compiled_dense_mlp_weight_fixed(mlp_in, gate_w, up_w, down_w);
    }
    let gate = gate_w.matmul_from(mlp_in);
    let up = up_w.matmul_from(mlp_in);
    let activated = InlineArray::fused_swiglu(&gate, &up);
    down_w.matmul_from(&activated)
}

// ============================================================================
// MoE forward
// ============================================================================
//
// Mirrors Python's Qwen3NextSparseMoeBlock.__call__:
//
//   gates = softmax(gate(x), axis=-1, precise=True)
//   inds  = argpartition(gates, kth=-top_k, axis=-1)[..., -top_k:]
//   scores = take_along_axis(gates, inds, axis=-1)
//   if norm_topk_prob: scores /= scores.sum(-1, keepdims=True)
//   y = switch_mlp(x, inds)                        # gather_mm
//   y = (y * scores[..., None]).sum(-2)
//   shared_y = shared_expert(x)
//   shared_y = sigmoid(shared_expert_gate(x)) * shared_y
//   return y + shared_y
//
// Input x: [B, T, hidden].  For decode T=1, B=1 → x is [1, 1, hidden].
// We work in [B*T, hidden] = [S, hidden] throughout, then reshape back.

#[inline]
fn moe_routed_forward(lw: &LayerWeights, x_flat: &InlineArray) -> InlineArray {
    // ── Router ──────────────────────────────────────────────────────────────
    // The experts a token goes to and their weights, `[S, top_k]` each, from
    // an f32 softmax as transformers computes it.
    let (inds, scores) = pmetal_runtime::native_moe::route_top_k_wyn(
        &lw.moe_router_w
            .as_ref()
            .expect("a MoE layer loads a router")
            .matmul_from(x_flat),
        lw.moe_top_k,
        lw.moe_train_top_k,
        lw.moe_norm_topk_prob,
        lw.moe_norm_rescale,
        x_flat.dtype_raw(),
    );

    // ── Expert dispatch: silu(gate) * up ───────────────────────────────────
    pmetal_runtime::native_moe::switch_glu(
        x_flat,
        lw.moe_gate_w
            .as_ref()
            .expect("invariant: MoE layer loads moe_gate_w"),
        lw.moe_up_w
            .as_ref()
            .expect("invariant: MoE layer loads moe_up_w"),
        lw.moe_down_w
            .as_ref()
            .expect("invariant: MoE layer loads moe_down_w"),
        &inds,
        &scores,
        InlineArray::fused_swiglu,
    )
}

pub(super) fn moe_forward(lw: &LayerWeights, x: &InlineArray) -> InlineArray {
    let b = x.dim(0);
    let t = x.dim(1);
    let h = x.dim(2);
    let s = b * t; // flattened sequence length

    let wyn_active = lw.moe_norm_rescale && lw.moe_top_k != lw.moe_train_top_k;
    if (1..=8).contains(&s) && !wyn_active && pmetal_runtime::decode::compiled_decode_enabled() {
        let shared = match (
            lw.shared_gate_w.as_ref(),
            lw.shared_up_w.as_ref(),
            lw.shared_down_w.as_ref(),
            lw.shared_expert_gate_w.as_ref(),
        ) {
            (Some(sg), Some(su), Some(sd), Some(sexp)) => Some((sg, su, sd, sexp)),
            _ => None,
        };
        return InlineArray::compiled_moe_layer_weight_fixed(
            x,
            lw.moe_router_w
                .as_ref()
                .expect("invariant: MoE layer loads moe_router_w"),
            lw.moe_gate_w
                .as_ref()
                .expect("invariant: MoE layer loads moe_gate_w"),
            lw.moe_up_w
                .as_ref()
                .expect("invariant: MoE layer loads moe_up_w"),
            lw.moe_down_w
                .as_ref()
                .expect("invariant: MoE layer loads moe_down_w"),
            shared,
            lw.moe_top_k,
            lw.moe_norm_topk_prob,
        );
    }

    // Flatten to [S, hidden].
    let x_flat = x.reshape(&[s, h]);
    let y_routed = moe_routed_forward(lw, &x_flat);

    // ── Shared expert ────────────────────────────────────────────────────────
    //
    // shared_expert(x): standard SwiGLU MLP with its own gate/up/down weights.
    // shared_expert_gate: Linear(hidden, 1) → sigmoid → scales shared output.
    // A sparse block without one (Qwen3-MoE) is just the routed experts.
    let (Some(shared_gate), Some(shared_up), Some(shared_down), Some(shared_scale)) = (
        lw.shared_gate_w.as_ref(),
        lw.shared_up_w.as_ref(),
        lw.shared_down_w.as_ref(),
        lw.shared_expert_gate_w.as_ref(),
    ) else {
        return y_routed.reshape(&[b, t, h]);
    };
    let sh_act = InlineArray::fused_swiglu(
        &shared_gate.matmul_from(&x_flat),
        &shared_up.matmul_from(&x_flat),
    );
    let sh_out = shared_down.matmul_from(&sh_act);

    // shared_expert_gate: [S, 1] sigmoid gate
    let sh_scale = shared_scale.matmul_from(&x_flat).sigmoid();
    let y_shared = sh_out.multiply(&sh_scale);

    // ── Combine ──────────────────────────────────────────────────────────────
    y_routed.add(&y_shared).reshape(&[b, t, h])
}

// ============================================================================
// GDN layer forward
// ============================================================================

/// The last `kernel_width - 1` inputs start at the number of new tokens.
/// Using `slice` + `contiguous` mirrors `mlx_lm/models/qwen3_5/layers.py`
/// with zero host `Vec<i32>` allocation or gather kernel: MLX shares the
/// storage when already compact and copies only when the tail would pin a
/// buffer larger than `nbytes + 16 KiB`.
/// Speculative replay already retains the full input for arbitrary rewinds.
fn conv_with_history(input: InlineArray, tokens: i32, replay: bool) -> (InlineArray, InlineArray) {
    let end = input.dim(1);
    let history = input.slice(&[0, tokens, 0], input.shape());
    if tokens >= 64 && end > tokens && !replay {
        let history = history.contiguous();
        (input.depends_on(&history), history)
    } else {
        (input, history)
    }
}

/// `gdn_forward`, appending the recurrence's inputs to `replays` when
/// given, so a speculative verify can rewind the layer to any prefix of the
/// block (see [`super::speculative`]). Recording takes the general path at
/// every length: the single-token tape doesn't expose its inputs.
pub(super) fn gdn_forward_recording(
    lw: &LayerWeights,
    normed: &InlineArray,
    cache: &mut GdnCache,
    dtype: i32,
    replays: Option<&mut Vec<GdnReplay>>,
) -> InlineArray {
    let nv = lw.gdn_nv;
    let nk = lw.gdn_nk;
    let dk = lw.gdn_dk;
    let dv = lw.gdn_dv;
    let kd = lw.gdn_kd;
    let cd = lw.gdn_cd;
    let ck = lw.gdn_ck;
    let b = normed.dim(0);
    let s = normed.dim(1);

    let fused_gdn =
        dk > 0 && dk % 32 == 0 && dk <= 256 && pmetal_runtime::inline_array::metal_available();
    // For decode-time T=1 (dense or quantized), replay the fixed-shape compiled
    // GDN tape instead of rebuilding the full op graph every step.
    if s == 1 && replays.is_none() && fused_gdn && pmetal_runtime::decode::compiled_decode_enabled()
    {
        if let (Some(qkv_w), Some(z_w), Some(b_w), Some(a_w), Some(out_w)) = (
            &lw.gdn_qkv_w,
            &lw.gdn_z_w,
            &lw.gdn_b_w,
            &lw.gdn_a_w,
            &lw.gdn_out_w,
        ) {
            let conv_state = cache
                .conv_state
                .take()
                .unwrap_or_else(|| InlineArray::zeros(&[b, ck - 1, cd], dtype));
            let ssm_state = cache
                .ssm_state
                .take()
                .unwrap_or_else(|| InlineArray::zeros(&[b, nv, dv, dk], 10));

            let (output, new_conv, new_state) = InlineArray::compiled_gdn_layer_weight_fixed(
                normed,
                qkv_w,
                z_w,
                b_w,
                a_w,
                lw.gdn_conv_w
                    .as_ref()
                    .expect("invariant: GDN layer loads gdn_conv_w"),
                lw.gdn_q_nw
                    .as_ref()
                    .expect("invariant: GDN layer loads gdn_q_nw"),
                lw.gdn_k_nw
                    .as_ref()
                    .expect("invariant: GDN layer loads gdn_k_nw"),
                lw.gdn_a_log
                    .as_ref()
                    .expect("invariant: GDN layer loads gdn_a_log"),
                lw.gdn_dt_bias
                    .as_ref()
                    .expect("invariant: GDN layer loads gdn_dt_bias"),
                lw.gdn_norm_w
                    .as_ref()
                    .expect("invariant: GDN layer loads gdn_norm_w"),
                out_w,
                &conv_state,
                &ssm_state,
                nv,
                nk,
                dk,
                dv,
                cd,
                ck,
                kd,
                lw.gdn_norm_eps,
                gdn_qk_rms_norm_eps(dk),
                lw.gdn_gate == GdnGateActivation::Sigmoid,
            );

            cache.conv_state = Some(new_conv);
            cache.ssm_state = Some(new_state);
            return output;
        }
    }

    // Unified path for all T (T=1 decode and T>1 prefill).
    // Structure mirrors Python's gated_delta_update exactly:
    //   1. 4 separate matmul projections (qkv, z, b, a)
    //   2. Conv1d with fused silu activation
    //   3. split → q/k/v + rms_norm on q/k
    //   4. fused_compute_g (shapeless=True compiled — opaque Compiled node)
    //   5. gdn_metal_step (CustomKernel, outside any compile boundary)
    //   6. fused_precise_swiglu (shapeless=True compiled — opaque Compiled node)
    //   7. out_proj matmul
    let qkv = lw
        .gdn_qkv_w
        .as_ref()
        .expect("invariant: GDN layer loads gdn_qkv_w")
        .matmul_from(normed);
    let z = lw
        .gdn_z_w
        .as_ref()
        .expect("invariant: GDN layer loads gdn_z_w")
        .matmul_from(normed)
        .reshape(&[b, s, nv, dv]);
    let b_val = lw
        .gdn_b_w
        .as_ref()
        .expect("invariant: GDN layer loads gdn_b_w")
        .matmul_from(normed);
    let a_val = lw
        .gdn_a_w
        .as_ref()
        .expect("invariant: GDN layer loads gdn_a_w")
        .matmul_from(normed);

    // Conv state: concat previous state + new QKV, take new state, apply conv1d + silu
    let conv_state = cache
        .conv_state
        .take()
        .unwrap_or_else(|| InlineArray::zeros(&[b, ck - 1, cd], dtype));
    let conv_in = conv_state.concatenate_2(&qkv, 1);

    let (conv_in, new_conv) = conv_with_history(conv_in, s, replays.is_some());
    let conv_out = conv_in
        .conv1d(
            lw.gdn_conv_w
                .as_ref()
                .expect("invariant: GDN layer loads gdn_conv_w"),
            1,
            0,
            1,
            cd,
        )
        .fused_silu();

    // Split conv_out → q [B,S,nk,dk], k [B,S,nk,dk], v [B,S,nv,dv]
    let mut conv_parts = conv_out.split(&[kd, kd * 2], -1);
    let v = conv_parts
        .pop()
        .expect("invariant: conv split into [q, k, v] must yield v")
        .reshape(&[b, s, nv, dv]);
    let k = conv_parts
        .pop()
        .expect("invariant: conv split into [q, k, v] must yield k")
        .reshape(&[b, s, nk, dk]);
    let q = conv_parts
        .pop()
        .expect("invariant: conv split into [q, k, v] must yield q")
        .reshape(&[b, s, nk, dk]);

    // Q/K normalization: transformers' L2 norm (and the 1/sqrt(Dk) query
    // scale) as one rms_norm; see `gdn_qk_rms_norm_eps` for the epsilon.
    let qk_eps = gdn_qk_rms_norm_eps(dk);
    let q = q.rms_norm(lw.gdn_q_nw.as_ref(), qk_eps);
    let k = k.rms_norm(lw.gdn_k_nw.as_ref(), qk_eps);

    // Decay gate: fused compute_g
    let g = InlineArray::fused_compute_g(
        lw.gdn_a_log
            .as_ref()
            .expect("invariant: GDN layer loads gdn_a_log"),
        &a_val,
        lw.gdn_dt_bias
            .as_ref()
            .expect("invariant: GDN layer loads gdn_dt_bias"),
    );
    let beta = b_val.sigmoid();

    // GDN Metal kernel recurrence
    let ssm_state = cache
        .ssm_state
        .take()
        .unwrap_or_else(|| InlineArray::zeros(&[b, nv, dv, dk], 10));
    let (out, new_state) = if fused_gdn {
        let standard = || InlineArray::gdn_metal_step(&q, &k, &v, &g, &beta, &ssm_state, s);
        if s >= 64
            && dk == 128
            && dv == 128
            && crate::env_flag::env_flag_default_on!("PMETAL_PACKED_GDN")
        {
            pmetal_runtime::gdn_packed::prefill(&q, &k, &v, &g, &beta, &ssm_state).unwrap_or_else(|error| {
                tracing::warn!(%error, "packed GDN unavailable, using standard Metal recurrence");
                standard()
            })
        } else {
            standard()
        }
    } else {
        pmetal_runtime::nn::gated_delta::gated_delta_with_gates(
            &q, &k, &v, &g, &beta, &ssm_state, None,
        )
        .expect("validated native GDN tensors must satisfy the recurrence")
    };
    if let Some(replays) = replays {
        replays.push(GdnReplay {
            keys: k,
            values: v,
            g,
            beta,
            initial_state: ssm_state,
            conv_input: conv_in,
            conv_kernel: ck,
        });
    }

    cache.conv_state = Some(new_conv);
    cache.ssm_state = Some(new_state);

    // Output: rms_norm → gate (in f32) → reshape → out_proj
    let out_n = out.rms_norm(lw.gdn_norm_w.as_ref(), lw.gdn_norm_eps);
    let gated = match lw.gdn_gate {
        GdnGateActivation::Silu => InlineArray::fused_precise_swiglu(&out_n, &z),
        GdnGateActivation::Sigmoid => InlineArray::precise_sigmoid_gate(&out_n, &z),
    };
    let flat = gated.reshape(&[b, s, -1]);
    lw.gdn_out_w
        .as_ref()
        .expect("invariant: GDN layer loads gdn_out_w")
        .matmul_from(&flat)
}

/// Tree-verify GDN forward pass: evaluates every node in a topological candidate
/// tree in one Metal pass (`conv1d_tree_silu` + `gdn_tree_verify`) without
/// mutating `cache`, recording [`GdnTreeReplay`] so the caller can commit ONLY
/// the accepted branch afterwards.
pub(super) fn gdn_forward_tree(
    lw: &LayerWeights,
    normed: &InlineArray,
    cache: &mut GdnCache,
    dtype: i32,
    parents_arr: &InlineArray,
    alive_arr: Option<&InlineArray>,
    replays: Option<&mut Vec<GdnTreeReplay>>,
) -> InlineArray {
    let nv = lw.gdn_nv;
    let nk = lw.gdn_nk;
    let dk = lw.gdn_dk;
    let dv = lw.gdn_dv;
    let kd = lw.gdn_kd;
    let cd = lw.gdn_cd;
    let ck = lw.gdn_ck;
    let b = normed.dim(0);
    let s = normed.dim(1);

    let qkv = lw
        .gdn_qkv_w
        .as_ref()
        .expect("invariant: GDN layer loads gdn_qkv_w")
        .matmul_from(normed);
    let z = lw
        .gdn_z_w
        .as_ref()
        .expect("invariant: GDN layer loads gdn_z_w")
        .matmul_from(normed)
        .reshape(&[b, s, nv, dv]);
    let b_val = lw
        .gdn_b_w
        .as_ref()
        .expect("invariant: GDN layer loads gdn_b_w")
        .matmul_from(normed);
    let a_val = lw
        .gdn_a_w
        .as_ref()
        .expect("invariant: GDN layer loads gdn_a_w")
        .matmul_from(normed);

    let conv_state = cache
        .conv_state
        .take()
        .unwrap_or_else(|| InlineArray::zeros(&[b, ck - 1, cd], dtype));
    let conv_out = pmetal_runtime::gdn_tree_kernel::conv1d_tree_silu(
        &conv_state,
        &qkv,
        lw.gdn_conv_w
            .as_ref()
            .expect("invariant: GDN layer loads gdn_conv_w"),
        parents_arr,
    )
    .expect("conv1d_tree_silu");

    let mut conv_parts = conv_out.split(&[kd, kd * 2], -1);
    let v = conv_parts
        .pop()
        .expect("invariant: conv split into [q, k, v] must yield v")
        .reshape(&[b, s, nv, dv]);
    let k = conv_parts
        .pop()
        .expect("invariant: conv split into [q, k, v] must yield k")
        .reshape(&[b, s, nk, dk]);
    let q = conv_parts
        .pop()
        .expect("invariant: conv split into [q, k, v] must yield q")
        .reshape(&[b, s, nk, dk]);

    let qk_eps = gdn_qk_rms_norm_eps(dk);
    let q = q.rms_norm(lw.gdn_q_nw.as_ref(), qk_eps);
    let k = k.rms_norm(lw.gdn_k_nw.as_ref(), qk_eps);

    let g = InlineArray::fused_compute_g(
        lw.gdn_a_log
            .as_ref()
            .expect("invariant: GDN layer loads gdn_a_log"),
        &a_val,
        lw.gdn_dt_bias
            .as_ref()
            .expect("invariant: GDN layer loads gdn_dt_bias"),
    );
    let beta = b_val.sigmoid();

    let ssm_state = cache
        .ssm_state
        .take()
        .unwrap_or_else(|| InlineArray::zeros(&[b, nv, dv, dk], 10));
    let out = pmetal_runtime::gdn_tree_kernel::gdn_tree_verify_with_alive(
        &q,
        &k,
        &v,
        &g,
        &beta,
        &ssm_state,
        parents_arr,
        alive_arr,
    )
    .expect("gdn_tree_verify");

    if let Some(replays) = replays {
        replays.push(GdnTreeReplay {
            keys: k,
            values: v,
            g,
            beta,
            initial_state: ssm_state.clone(),
            conv_state_in: conv_state.clone(),
            qkv_in: qkv,
            conv_kernel: ck,
        });
    }

    // Leave pre-tree states intact until `commit_tree_gdn` advances the
    // accepted branch.
    cache.conv_state = Some(conv_state);
    cache.ssm_state = Some(ssm_state);

    let out_n = out.rms_norm(lw.gdn_norm_w.as_ref(), lw.gdn_norm_eps);
    let gated = match lw.gdn_gate {
        GdnGateActivation::Silu => InlineArray::fused_precise_swiglu(&out_n, &z),
        GdnGateActivation::Sigmoid => InlineArray::precise_sigmoid_gate(&out_n, &z),
    };
    let flat = gated.reshape(&[b, s, -1]);
    lw.gdn_out_w
        .as_ref()
        .expect("invariant: GDN layer loads gdn_out_w")
        .matmul_from(&flat)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conv_history_keeps_exact_tail_without_pinning_prompt() {
        for (batch, tokens, width, channels, replay) in [
            (1, 1, 4, 2, false),
            (1, 63, 4, 2, false),
            (1, 64, 4, 2, false),
            (1, 64, 4, 256, false), // > 16 KiB: MLX contiguous() copies to unpin prompt
            (2, 129, 6, 2, false),
            (1, 65, 4, 2, true),
        ] {
            let end = tokens + width - 1;
            let data: Vec<_> = (0..batch * end * channels)
                .map(|x| (x % 97) as f32)
                .collect();
            let input = InlineArray::from_f32_slice(&data, &[batch, end, channels]);
            let (full, mut tail) = conv_with_history(input, tokens, replay);
            full.try_eval().unwrap();
            assert_eq!(tail.shape(), &[batch, width - 1, channels]);
            if batch == 1
                && tokens >= 64
                && !replay
                && data.len() * size_of::<f32>()
                    > (width - 1) as usize * channels as usize * size_of::<f32>() + 16_384
            {
                let base = full.try_data_ptr().unwrap() as usize;
                let ptr = tail.try_data_ptr().unwrap() as usize;
                assert!(!(base..base + data.len() * size_of::<f32>()).contains(&ptr));
            }
            let expected: Vec<_> = data
                .chunks_exact(end as usize * channels as usize)
                .flat_map(|chunk| chunk[tokens as usize * channels as usize..].iter().copied())
                .collect();
            assert_eq!(tail.to_f32_vec(expected.len()).unwrap(), expected);
            let mut full = full;
            assert_eq!(full.to_f32_vec(data.len()).unwrap(), data);
        }
    }

    #[test]
    fn folded_qk_rms_norm_matches_explicit_l2norm_scaling() {
        let dk = 128i32;
        let eps = 1e-6f32;
        let data: Vec<f32> = (0..2 * dk).map(|i| ((i as f32) * 0.13).sin()).collect();
        let x = InlineArray::from_f32_slice(&data, &[1, 2, 1, dk]);
        let inv_scale = (dk as f32).sqrt().recip();
        let q_nw =
            InlineArray::ones(&[dk], 10).multiply(&InlineArray::from_f32(inv_scale * inv_scale));
        let k_nw = InlineArray::ones(&[dk], 10).multiply(&InlineArray::from_f32(inv_scale));
        let qk_eps = gdn_qk_rms_norm_eps(dk);

        let mut got_q = x.rms_norm(Some(&q_nw), qk_eps);
        let mut got_k = x.rms_norm(Some(&k_nw), qk_eps);
        let qv = got_q.to_f32_vec(data.len()).unwrap();
        let kv = got_k.to_f32_vec(data.len()).unwrap();

        for row in 0..2usize {
            let slice = &data[row * dk as usize..(row + 1) * dk as usize];
            let sum_sq: f32 = slice.iter().map(|v| v * v).sum();
            let norm = (sum_sq + eps).sqrt();
            for (c, &val) in slice.iter().enumerate() {
                let want_k = val / norm;
                let want_q = want_k * inv_scale;
                let idx = row * dk as usize + c;
                assert!((kv[idx] - want_k).abs() < 1e-6, "k[{idx}] drift");
                assert!((qv[idx] - want_q).abs() < 1e-6, "q[{idx}] drift");
            }
        }
    }
}
