//! Gated delta rule (GDN) linear attention for Qwen 3.5's recurrent layers.
//!
//! The rule (Yang, Kautz and Hatamizadeh, "Gated Delta Networks: Improving
//! Mamba2 with Delta Rule", ICLR 2025), per head with state `S ∈ ℝ^{Dv×Dk}`:
//!
//! ```text
//! S ← S · diag(g_t)
//! S ← S + β_t (v_t − S k_t) k_tᵀ
//! y_t = S q_t
//! ```
//!
//! It costs `O(1)` per generated token. Three implementations of it live here
//! and [`gated_delta_update`] chooses between them:
//!
//! - the fused Metal kernel, for inference where it fits (it has no VJP);
//! - the chunkwise parallel algorithm of
//!   Yang et al., "Parallelizing Linear Transformers with the Delta Rule over
//!   Sequence Length" (NeurIPS 2024): the WY representation turns each chunk
//!   of `C = 64` tokens into a few batched matmuls and leaves only the
//!   `O(T / C)` state hand-offs sequential. Differentiable, so training uses
//!   it for sequences longer than a chunk;
//! - the plain recurrence, for decode and short inputs.
//!
//! Every path carries the recurrence in f32 whatever the inputs' dtype and
//! returns the output in the queries' dtype and the state in the state's.
//!
//! The tests hold all three to a float64 implementation of the rule, values
//! and gradients.
//!
//! # Shapes
//!
//! - q, k: `[B, T, Hk, Dk]` (key heads, may differ from value heads)
//! - v: `[B, T, Hv, Dv]`
//! - g: `[B, T, Hv]` (scalar gating) or `[B, T, Hv, Dk]` (vectorized)
//! - beta: `[B, T, Hv]`
//! - state: `[B, Hv, Dv, Dk]`

use crate::compat::{Array, Dtype, Exception, ops};

/// Default chunk size for the chunkwise parallel GDN algorithm: sequences
/// longer than this take the chunk path.
const DEFAULT_GDN_CHUNK_SIZE: i32 = 64;
/// The chunk size for sequences of [`LONG_SEQUENCE`] tokens or more. Each
/// chunk hands its state to the next through a dozen small kernels (and twice
/// that on the backward pass), so the hand-offs, not the matmuls, set the
/// time of a long sequence: a forward and backward at 4,096 tokens (16 key
/// heads, 32 value heads, width 128, bf16) took 179 ms at 64 and 125 ms at
/// 128, with the same accuracy (the tests hold both to the rule in float64).
/// Past 128 it stops paying (121 ms at 256).
const LONG_SEQUENCE_CHUNK_SIZE: i32 = 128;
const LONG_SEQUENCE: i32 = 512;
const GDN_CHUNK_SIZE_ENV_VAR: &str = "PMETAL_GDN_CHUNK_SIZE";

fn sanitize_gdn_chunk_size(chunk_size: i32) -> i32 {
    chunk_size.clamp(16, 512)
}

/// The chunk size the environment asks for, else the default for a sequence
/// of `seq_len` tokens. The environment is read once: this runs for every
/// layer of every forward pass.
fn configured_gdn_chunk_size(seq_len: i32) -> i32 {
    static FROM_ENV: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
    (*FROM_ENV.get_or_init(|| {
        std::env::var(GDN_CHUNK_SIZE_ENV_VAR)
            .ok()
            .and_then(|value| value.parse::<i32>().ok())
            .map(sanitize_gdn_chunk_size)
    }))
    .unwrap_or(if seq_len >= LONG_SEQUENCE {
        LONG_SEQUENCE_CHUNK_SIZE
    } else {
        DEFAULT_GDN_CHUNK_SIZE
    })
}

fn resolve_chunk_size_override(chunk_size_override: Option<i32>, seq_len: i32) -> Option<i32> {
    match chunk_size_override {
        Some(value) if value <= 0 => None,
        Some(value) => Some(sanitize_gdn_chunk_size(value)),
        None => Some(configured_gdn_chunk_size(seq_len)),
    }
}

/// Compute gating decay: g = exp(-exp(A_log) * softplus(a + dt_bias))
///
/// Uses the runtime's fused `compute_g` kernel (single dispatch instead of 6 ops).
///
/// # Arguments
/// * `a_log` - Log of decay rates, shape `[Hv]`
/// * `a` - Per-token gating input, shape `[B, T, Hv]`
/// * `dt_bias` - Learnable bias, shape `[Hv]`
///
/// # Returns
/// Gating decay values, shape `[B, T, Hv]`
pub fn compute_g(a_log: &Array, a: &Array, dt_bias: &Array) -> Result<Array, Exception> {
    Ok(Array::fused_compute_g(a_log, a, dt_bias))
}

/// Single recurrent step (ops-based reference).
///
/// Computes one step of the delta-rule recurrence using standard MLX ops.
///
/// # Arguments
/// * `q`, `k` - Query/key for this step, shape `[B, H, Dk]`
/// * `v` - Value for this step, shape `[B, H, Dv]`
/// * `g` - Gating decay, shape `[B, H]` or `[B, H, Dk]`
/// * `beta` - Beta gate, shape `[B, H]`
/// * `state` - Current recurrent state, shape `[B, H, Dv, Dk]`
/// * `mask` - Optional mask for this step, shape `[B]`
///
/// # Returns
/// (output `[B, H, Dv]`, new_state `[B, H, Dv, Dk]`)
fn gated_delta_step(
    q: &Array,
    k: &Array,
    v: &Array,
    g: &Array,
    beta: &Array,
    state: &Array,
) -> Result<(Array, Array), Exception> {
    // Decay: state = state * g
    // g can be [B, H] (scalar) or [B, H, Dk] (vectorized)
    let decayed_state = match g.ndim() {
        2 => {
            // [B, H] -> [B, H, 1, 1] for broadcasting with [B, H, Dv, Dk]
            let g_expanded = g.reshape(&[g.dim(0), g.dim(1), 1, 1]);
            state.multiply(&g_expanded)
        }
        3 => {
            // [B, H, Dk] -> [B, H, 1, Dk] for broadcasting with [B, H, Dv, Dk]
            let g_expanded = g.reshape(&[g.dim(0), g.dim(1), 1, g.dim(2)]);
            state.multiply(&g_expanded)
        }
        _ => {
            return Err(Exception::custom(format!(
                "Unsupported gating shape: {:?}",
                g.shape()
            )));
        }
    };

    // kv_mem = sum(decayed_state * k, axis=-1) -> [B, H, Dv]
    // k is [B, H, Dk], expand to [B, H, 1, Dk]
    let k_expanded = k.reshape(&[k.dim(0), k.dim(1), 1, k.dim(2)]);
    let kv_mem = decayed_state.multiply(&k_expanded).sum_axis(-1, false);

    // delta = (v - kv_mem) * beta
    // v is [B, H, Dv], beta is [B, H] -> [B, H, 1]
    let beta_expanded = beta.reshape(&[beta.dim(0), beta.dim(1), 1]);
    let delta = v.subtract(&kv_mem).multiply(&beta_expanded);

    // new_state = decayed_state + k^T * delta (outer product)
    // k_expanded: [B, H, 1, Dk], delta: [B, H, Dv] -> [B, H, Dv, 1]
    let delta_expanded = delta.reshape(&[delta.dim(0), delta.dim(1), delta.dim(2), 1]);
    let new_state = decayed_state.add(&k_expanded.multiply(&delta_expanded));

    // y = sum(new_state * q, axis=-1) -> [B, H, Dv]
    let q_expanded = q.reshape(&[q.dim(0), q.dim(1), 1, q.dim(2)]);
    let y = new_state.multiply(&q_expanded).sum_axis(-1, false);

    Ok((y, new_state))
}

fn gated_delta_step_ops(
    q: &Array,
    k: &Array,
    v: &Array,
    g: &Array,
    beta: &Array,
    state: &Array,
    mask: Option<&Array>,
) -> Result<(Array, Array), Exception> {
    let old_state = state.clone();
    let (y, new_state) = gated_delta_step(q, k, v, g, beta, state)?;

    // Apply mask: if masked, keep old state
    let new_state = if let Some(mask) = mask {
        // mask is [B], expand to [B, 1, 1, 1] for broadcasting
        let mask_expanded = mask.reshape(&[mask.dim(0), 1, 1, 1]);
        ops::where_fn(&mask_expanded, &new_state, &old_state)
    } else {
        new_state
    };

    Ok((y, new_state))
}

/// Decode-specialized GDN path for `T = 1`.
///
/// This keeps the reference MLX recurrence math but removes the sequential loop,
/// timestep slicing, and output stacking overhead from the generic short-sequence path.
fn gated_delta_decode_ops(
    q: &Array,
    k: &Array,
    v: &Array,
    g: &Array,
    beta: &Array,
    state: &Array,
) -> Result<(Array, Array), Exception> {
    let b = q.dim(0);
    let hk = q.dim(2);
    let dk = q.dim(3);
    let hv = v.dim(2);
    let dv = v.dim(3);

    let repeat_factor = hv / hk;
    let (q_rep, k_rep);
    let (q, k) = if repeat_factor > 1 {
        q_rep = ops::repeat_axis(q.clone(), repeat_factor, 2);
        k_rep = ops::repeat_axis(k.clone(), repeat_factor, 2);
        (&q_rep, &k_rep)
    } else {
        (q, k)
    };

    let q_t = q.reshape(&[b, hv, dk]);
    let k_t = k.reshape(&[b, hv, dk]);
    let v_t = v.reshape(&[b, hv, dv]);
    let g_t = match g.ndim() {
        3 => g.reshape(&[b, hv]),
        4 => g.reshape(&[b, hv, dk]),
        _ => {
            return Err(Exception::custom(format!(
                "Unsupported decode gating shape: {:?}",
                g.shape()
            )));
        }
    };
    let beta_t = beta.reshape(&[b, hv]);

    let (y, new_state) = gated_delta_step(&q_t, &k_t, &v_t, &g_t, &beta_t, state)?;
    Ok((y.reshape(&[b, 1, hv, dv]), new_state))
}

/// Whether any input is narrower than f32. The recurrence is carried in f32
/// whatever the inputs' dtype (as the fused kernel does): a state accumulated
/// in bf16 over a few hundred steps drifts far outside bf16's own rounding of
/// the result.
fn needs_widening(inputs: &[&Array], state: Option<&Array>) -> bool {
    inputs
        .iter()
        .copied()
        .chain(state)
        .any(|a| a.dtype() != Dtype::Float32)
}

fn to_f32(a: &Array) -> Array {
    a.as_dtype(Dtype::Float32.as_i32())
}

/// Ops-based sequential implementation for prompt prefill.
///
/// Processes each timestep sequentially through the recurrence.
/// Supports both scalar and vectorized gating, and GQA (Hv > Hk).
///
/// # Arguments
/// * `q`, `k` - Shape `[B, T, Hk, Dk]`
/// * `v` - Shape `[B, T, Hv, Dv]`
/// * `g` - Shape `[B, T, Hv]` (scalar) or `[B, T, Hv, Dk]` (vectorized)
/// * `beta` - Shape `[B, T, Hv]`
/// * `state` - Optional initial state `[B, Hv, Dv, Dk]` (zeros if None)
/// * `mask` - Optional mask `[B, T]`
///
/// # Returns
/// (output `[B, T, Hv, Dv]`, final_state `[B, Hv, Dv, Dk]`)
pub(crate) fn gated_delta_ops(
    q: &Array,
    k: &Array,
    v: &Array,
    g: &Array,
    beta: &Array,
    state: Option<&Array>,
    mask: Option<&Array>,
) -> Result<(Array, Array), Exception> {
    let b = q.dim(0);
    let t = q.dim(1);
    let hk = q.dim(2);
    let dk = q.dim(3);
    let hv = v.dim(2);
    let dv = v.dim(3);

    if needs_widening(&[q, k, v, g, beta], state) {
        let state_dtype = state.map_or(q.dtype(), Array::dtype);
        let widened = state.map(to_f32);
        let (y, new_state) = gated_delta_ops(
            &to_f32(q),
            &to_f32(k),
            &to_f32(v),
            &to_f32(g),
            &to_f32(beta),
            widened.as_ref(),
            mask,
        )?;
        return Ok((
            y.as_dtype(q.dtype().as_i32()),
            new_state.as_dtype(state_dtype.as_i32()),
        ));
    }

    // Initialize state if not provided
    let mut state = if let Some(s) = state {
        s.clone()
    } else {
        ops::zeros(&[b, hv, dv, dk], Dtype::Float32)
    };

    if t == 1 && mask.is_none() {
        return gated_delta_decode_ops(q, k, v, g, beta, &state);
    }

    // Handle GQA: repeat q, k along head dim if Hv > Hk
    let repeat_factor = hv / hk;
    let (q_rep, k_rep);
    let (q, k) = if repeat_factor > 1 {
        q_rep = ops::repeat_axis(q.clone(), repeat_factor, 2);
        k_rep = ops::repeat_axis(k.clone(), repeat_factor, 2);
        (&q_rep, &k_rep)
    } else {
        (q, k)
    };

    let mut ys = Vec::with_capacity(t as usize);

    for t_idx in 0..t {
        let next = t_idx + 1;
        // Slice timestep t: [B, 1, H, D] -> squeeze axis 1 -> [B, H, D]
        let step = |x: &Array| {
            let mut stop: Vec<i32> = x.shape().to_vec();
            stop[1] = next;
            let mut start = vec![0; stop.len()];
            start[1] = t_idx;
            x.slice(&start, &stop).squeeze(1)
        };
        let (y, new_state) = gated_delta_step_ops(
            &step(q),
            &step(k),
            &step(v),
            &step(g),
            &step(beta),
            &state,
            mask.map(step).as_ref(),
        )?;
        state = new_state;
        ys.push(y);
    }

    // Stack outputs: Vec<[B, Hv, Dv]> -> [B, T, Hv, Dv]
    let y = ops::stack_axis(&ys, 1);

    Ok((y, state))
}

// ============================================================================
// Chunkwise parallel GDN (WY factorization)
// ============================================================================

/// Compute lower-triangular decay matrix from log-space gating values.
///
/// Given `log_g` of shape `[*, C]`, computes a `[*, C, C]` lower-triangular
/// matrix where `Γ[i,j] = exp(Σ_{m=j+1}^{i} log_g[m])` for `i > j`,
/// `Γ[i,i] = 1`, and `Γ[i,j] = 0` for `i < j`.
///
/// Uses cumulative sum in log-space: `Γ[i,j] = exp(cumsum[i] - cumsum[j])`.
/// The upper triangle is sent to `-inf` before the exponential rather than
/// zeroed after it: there `cumsum[i] - cumsum[j]` is the *positive* total
/// decay between the two positions, which passes `ln(f32::MAX)` = 88 as soon
/// as a chunk forgets quickly (64 steps of a decay of 0.25), and an `inf`
/// masked by a `where` afterwards still turns the backward pass into
/// `0 · inf = NaN`.
fn chunk_decay_matrix(log_g: &Array) -> Result<Array, Exception> {
    let chunk = log_g.dim(-1);
    let cs = log_g.cumsum(-1);
    let cs_i = ops::expand_dims(&cs, -1); // [*, C, 1]
    let cs_j = ops::expand_dims(&cs, -2); // [*, 1, C]
    let log_decay = cs_i.subtract(&cs_j); // [*, C, C]
    let lower = Array::tri(chunk, chunk, 0, Dtype::Float32.as_i32());
    let zero = Array::from_f32(0.0);
    let upper_to_neg_inf = lower
        .equal(&zero)
        .where_cond(&Array::from_f32(f32::NEG_INFINITY), &zero);
    Ok(log_decay.add(&upper_to_neg_inf).exp()) // diagonal = exp(0) = 1
}

/// Single-dispatch Metal kernel computing `X = M⁻¹` for a batch of unit
/// lower-triangular `f32` matrices `M` of shape `[N, C, C]` via exact
/// column-parallel forward substitution:
///
/// ```text
/// X[i, j] = 0                          (i < j)
/// X[j, j] = 1
/// X[i, j] = -Σ_{k=j}^{i-1} M[i, k] X[k, j]  (i > j)
/// ```
///
/// Each thread `(j, mat_idx)` owns one column `j` of one matrix `mat_idx`
/// independently (zero threadgroup barriers, 100% coalesced row writes/reads
/// across `j`, zero shared-memory limit for any `C`). Unlike Neumann repeated
/// squaring `Π(I + (-A)^{2^k})` — whose intermediate powers grow as `C choose
/// C/2` (~10¹⁸ at `C=64`, ~10³⁷ at `C=128`) and overflow `f32` to `NaN` on
/// correlated/long Qwen 3.5 sequences — forward substitution never leaves the
/// true inverse's `O(1)` magnitude.
fn unit_lower_inv_kernel() -> &'static crate::MetalKernel {
    static KERNEL: std::sync::OnceLock<crate::MetalKernel> = std::sync::OnceLock::new();
    KERNEL.get_or_init(|| {
        const SOURCE: &str = r#"
            uint j = thread_position_in_grid.x;
            uint mat_idx = thread_position_in_grid.y;
            uint C = uint(m_shape[1]);
            uint n_mats = uint(m_shape[0]);
            if (j >= C || mat_idx >= n_mats) {
                return;
            }
            ulong base = ulong(mat_idx) * ulong(C) * ulong(C);
            for (uint i = 0; i < j; ++i) {
                out[base + ulong(i) * ulong(C) + ulong(j)] = 0.0f;
            }
            out[base + ulong(j) * ulong(C) + ulong(j)] = 1.0f;
            if (C <= 32) {
                float col[32];
                col[j] = 1.0f;
                for (uint i = j + 1; i < C; ++i) {
                    float acc = 0.0f;
                    ulong row_base = base + ulong(i) * ulong(C);
                    for (uint k = j; k < i; ++k) {
                        acc = fma(m[row_base + ulong(k)], col[k], acc);
                    }
                    float val = -acc;
                    col[i] = val;
                    out[row_base + ulong(j)] = val;
                }
            } else {
                // Avoid a 128-element private register array spill on Apple GPUs
                // for larger chunks by reading previously stored column entries.
                for (uint i = j + 1; i < C; ++i) {
                    float acc = 0.0f;
                    ulong row_base = base + ulong(i) * ulong(C);
                    for (uint k = j; k < i; ++k) {
                        acc = fma(m[row_base + ulong(k)], out[base + ulong(k) * ulong(C) + ulong(j)], acc);
                    }
                    out[row_base + ulong(j)] = -acc;
                }
            }
        "#;
        crate::MetalKernel::new("pmetal_unit_lower_inv_f32", &["m"], &["out"], SOURCE, "")
            .expect("pmetal_unit_lower_inv_f32 source has no NUL byte")
    })
}

/// The inverse of `m = I + A`, `A` strictly lower triangular, for a batch of
/// matrices `[..., C, C]`, differentiable in `m`.
///
/// The inverse `Y₀ = sg(M⁻¹)` is computed on GPU in a single Metal forward-
/// substitution dispatch (stable for every chunk size `16..=512`, immune to
/// Neumann power overflow) and given its exact first-order analytical
/// derivative `d(M⁻¹) = −M⁻¹ dM M⁻¹` via:
///
/// ```text
/// Y = Y₀ − Y₀ (M − sg(M)) Y₀,        Y₀ = sg(M⁻¹)
/// ```
///
/// which equals `Y₀` exactly forward (`M − sg(M) = 0`) while autograd sees the
/// exact first-order VJP for `k`, `β`, and `g`.
fn unit_lower_inverse(m: &Array) -> Array {
    let m_const = m.stop_gradient();
    let orig_shape = m_const.shape().to_vec();
    let chunk = m_const.dim(-1);
    if chunk <= 1 {
        let eye = ops::eye(chunk.max(1), Dtype::Float32);
        return ops::broadcast_to(&eye, &orig_shape);
    }

    let mat_elems = (chunk as usize) * (chunk as usize);
    let n_mats = (m_const.size() / mat_elems) as i32;
    let inverse = if n_mats > 0 {
        let flat = m_const
            .as_dtype(Dtype::Float32.as_i32())
            .reshape(&[n_mats, chunk, chunk]);
        let tg_x = 64_i32.min(chunk).max(1);
        let tg_y = (256 / tg_x).min(n_mats).max(1);
        let out_shape = [n_mats, chunk, chunk];
        let fused = crate::inline_array::metal_available().then(|| {
            unit_lower_inv_kernel().call(
                &[&flat],
                &[(&out_shape[..], Dtype::Float32)],
                [chunk, n_mats, 1],
                [tg_x, tg_y, 1],
                &[],
            )
        });
        match fused {
            Some(Ok(mut outs)) => outs.pop().expect("one output").reshape(&orig_shape),
            // Repeated powers lose precision even for a matrix of prefix sums.
            // The detached solve uses the same analytical VJP on both devices.
            None | Some(Err(_)) => flat.tri_inv(false, true).reshape(&orig_shape),
        }
    } else {
        m_const.clone()
    };

    if !m.is_tracer() {
        return inverse;
    }
    let delta = m.subtract(&m_const);
    inverse.subtract(&ops::matmul(&ops::matmul(&inverse, &delta), &inverse))
}

/// Chunkwise parallel GDN implementation.
///
/// Splits the sequence into chunks of size `chunk_size` and uses the WY
/// factorization to parallelize intra-chunk computation. Only inter-chunk
/// state propagation remains sequential (O(T/C) steps instead of O(T)).
///
/// # Algorithm (per chunk)
///
/// 1. **Decay matrix** `Γ[i,j]`: lower-triangular cumulative gating decay
/// 2. **WY system** `A = tril(diag(β) * Γ * KK^T, -1)`: captures intra-chunk
///    recurrence dependencies. Solve `δ = (I+A)^{-1} @ u` via `tri_inv`.
/// 3. **Inter-chunk output**: `y_inter = Γ_init * (Q @ S₀^T)`
/// 4. **Intra-chunk output**: `y_intra = tril(Γ * QK^T) @ δ`
/// 5. **State update**: `S_{c+1} = Γ_total * S_c + (Γ_last * δ)^T @ K`
///
/// # Arguments
/// * `q`, `k` - Shape `[B, T, Hk, Dk]` (GQA handled internally)
/// * `v` - Shape `[B, T, Hv, Dv]`
/// * `g` - Shape `[B, T, Hv]` (scalar gating, already computed)
/// * `beta` - Shape `[B, T, Hv]`
/// * `state` - Initial state `[B, Hv, Dv, Dk]`
/// * `mask` - Optional mask `[B, T]` (1=valid, 0=padded)
///
/// # Returns
/// (output `[B, T, Hv, Dv]`, final_state `[B, Hv, Dv, Dk]`)
#[allow(clippy::too_many_arguments)]
fn gated_delta_chunk_ops_impl(
    q: &Array,
    k: &Array,
    v: &Array,
    g: &Array,
    beta: &Array,
    state: &Array,
    mask: Option<&Array>,
    chunk_size: i32,
) -> Result<(Array, Array), Exception> {
    if needs_widening(&[q, k, v, g, beta], Some(state)) {
        let (y, new_state) = gated_delta_chunk_ops_impl(
            &to_f32(q),
            &to_f32(k),
            &to_f32(v),
            &to_f32(g),
            &to_f32(beta),
            &to_f32(state),
            mask,
            chunk_size,
        )?;
        return Ok((
            y.as_dtype(q.dtype().as_i32()),
            new_state.as_dtype(state.dtype().as_i32()),
        ));
    }

    let b = q.dim(0);
    let t = q.dim(1);
    let hk = q.dim(2);
    let dk = q.dim(3);
    let hv = v.dim(2);
    let dv = v.dim(3);
    let c = sanitize_gdn_chunk_size(chunk_size);

    // Handle GQA: repeat q, k along head dim if Hv > Hk
    let repeat_factor = hv / hk;
    let (q_rep, k_rep);
    let (q, k) = if repeat_factor > 1 {
        q_rep = ops::repeat_axis(q.clone(), repeat_factor, 2);
        k_rep = ops::repeat_axis(k.clone(), repeat_factor, 2);
        (&q_rep, &k_rep)
    } else {
        (q, k)
    };
    let h = hv;

    // Apply mask: g=1 (no decay) and beta=0 (no update) for masked positions
    let (g, beta) = if let Some(mask) = mask {
        let mask_exp = ops::expand_dims(mask, -1); // [B, T, 1]
        let ones = ops::ones(g.shape(), g.dtype());
        let zeros = ops::zeros(beta.shape(), beta.dtype());
        let g = ops::where_fn(&mask_exp, g, &ones);
        let beta = ops::where_fn(&mask_exp, beta, &zeros);
        (g, beta)
    } else {
        (g.clone(), beta.clone())
    };

    // Pad T to be divisible by C if needed
    let pad_len = (c - (t % c)) % c;
    let t_padded = t + pad_len;
    let n_chunks = t_padded / c;

    let (q, k, v, g, beta) = if pad_len > 0 {
        let q_pad = ops::zeros(&[b, pad_len, h, dk], q.dtype());
        let k_pad = ops::zeros(&[b, pad_len, h, dk], k.dtype());
        let v_pad = ops::zeros(&[b, pad_len, h, dv], v.dtype());
        let g_pad = ops::ones(&[b, pad_len, h], g.dtype());
        let beta_pad = ops::zeros(&[b, pad_len, h], beta.dtype());

        let q = ops::concatenate_axis(&[q, &q_pad], 1);
        let k = ops::concatenate_axis(&[k, &k_pad], 1);
        let v = ops::concatenate_axis(&[v, &v_pad], 1);
        let g = ops::concatenate_axis(&[&g, &g_pad], 1);
        let beta = ops::concatenate_axis(&[&beta, &beta_pad], 1);
        (q, k, v, g, beta)
    } else {
        (q.clone(), k.clone(), v.clone(), g, beta)
    };

    // Transpose to [B, H, T, D] for batched matmul
    let q = q.transpose_axes(&[0, 2, 1, 3]); // [B, H, T_padded, Dk]
    let k = k.transpose_axes(&[0, 2, 1, 3]); // [B, H, T_padded, Dk]
    let v = v.transpose_axes(&[0, 2, 1, 3]); // [B, H, T_padded, Dv]
    let g = g.transpose_axes(&[0, 2, 1]); // [B, H, T_padded]
    let beta = beta.transpose_axes(&[0, 2, 1]); // [B, H, T_padded]

    // Identity matrix for WY factorization (reused across chunks)
    let eye = ops::eye(c, Dtype::Float32); // [C, C]
    let bh = b * h;

    // ========================================================================
    // Phase 1: Precompute per-chunk data (state-independent) and collect
    //          (I+A) matrices for batched tri_inv.
    // ========================================================================
    struct ChunkPrecomp {
        q_c: Array,            // [B, H, C, Dk]
        k_c: Array,            // [B, H, C, Dk]
        beta_v: Array,         // [B, H, C, Dv]
        beta_gamma_row: Array, // [B, H, 1, C]
        gamma_init: Array,     // [B, H, C]
        gamma_total: Array,    // [B, H]
        gamma_last: Array,     // [B, H, C]
        qk_decay: Array,       // [B, H, C, C]
    }

    let mut chunks: Vec<ChunkPrecomp> = Vec::with_capacity(n_chunks as usize);
    let mut i_plus_a_list: Vec<Array> = Vec::with_capacity(n_chunks as usize);

    for ci in 0..n_chunks {
        let start = ci * c;
        let end = start + c;

        // Extract chunk data via slice
        let q_c = q.slice(&[0, 0, start, 0], &[b, h, end, q.dim(3)]); // [B, H, C, Dk]
        let k_c = k.slice(&[0, 0, start, 0], &[b, h, end, k.dim(3)]); // [B, H, C, Dk]
        let v_c = v.slice(&[0, 0, start, 0], &[b, h, end, v.dim(3)]); // [B, H, C, Dv]
        let g_c = g.slice(&[0, 0, start], &[b, h, end]); // [B, H, C]
        let beta_c = beta.slice(&[0, 0, start], &[b, h, end]); // [B, H, C]

        // Decay matrix: clamp log result (not exp-space input) to prevent -inf/NaN in f16
        let log_g_c = g_c.log(); // [B, H, C]
        let log_g_c = ops::maximum(&log_g_c, &Array::from_f32(-30.0)); // Clamp log-space
        let cs = log_g_c.cumsum(-1); // [B, H, C]
        let decay_c = chunk_decay_matrix(&log_g_c)?; // [B, H, C, C]

        let gamma_init = cs.exp(); // [B, H, C]

        let cs_last = cs.slice(&[0, 0, c - 1], &[b, h, c]).squeeze(-1); // [B, H]
        let gamma_total = cs_last.exp(); // [B, H]

        let cs_last_exp = ops::expand_dims(&cs_last, -1); // [B, H, 1]
        let gamma_last = cs_last_exp.subtract(&cs).exp(); // [B, H, C]

        // WY factorization: build (I + A) matrix
        let k_c_t = k_c.transpose_axes(&[0, 1, 3, 2]); // [B, H, Dk, C]
        let kk_t = ops::matmul(&k_c, &k_c_t); // [B, H, C, C]
        let beta_col = ops::expand_dims(&beta_c, -1); // [B, H, C, 1]
        let a_mat = ops::tril(&beta_col.multiply(&decay_c).multiply(&kk_t), -1);
        let i_plus_a = a_mat.add(&eye); // [B, H, C, C]

        // Precompute beta*v and beta*gamma_init (both state-independent)
        let beta_v = beta_col.multiply(&v_c); // [B, H, C, Dv]
        let beta_gamma = beta_c.multiply(&gamma_init); // [B, H, C]
        let beta_gamma_row = ops::expand_dims(&beta_gamma, -2); // [B, H, 1, C]

        // Precompute intra-chunk decay-weighted QK^T
        let qk_t = ops::matmul(&q_c, &k_c_t); // [B, H, C, C]
        let qk_decay = ops::tril(&decay_c.multiply(&qk_t), 0); // [B, H, C, C]

        // Flatten (I+A) to [B*H, C, C] for batched tri_inv
        i_plus_a_list.push(i_plus_a.reshape(&[bh, c, c]));

        chunks.push(ChunkPrecomp {
            q_c,
            k_c,
            beta_v,
            beta_gamma_row,
            gamma_init,
            gamma_total,
            gamma_last,
            qk_decay,
        });
    }

    // ========================================================================
    // Phase 2: Single batched tri_inv call (1 CPU sync instead of N).
    // ========================================================================
    let i_plus_a_refs: Vec<&Array> = i_plus_a_list.iter().collect();
    let batched_ipa = ops::concatenate_axis(&i_plus_a_refs, 0); // [N*B*H, C, C]
    let batched_inv = unit_lower_inverse(&batched_ipa);

    // Split back per-chunk and precompute delta_v, t_inv_bg
    struct ChunkInvData {
        delta_v: Array,  // [B, H, C, Dv]  = T_inv @ beta_v
        t_inv_bg: Array, // [B, H, C, C]   = T_inv * beta_gamma_row
    }

    let mut inv_data: Vec<ChunkInvData> = Vec::with_capacity(n_chunks as usize);
    for ci in 0..n_chunks {
        let ci = ci as usize;
        let start = (ci as i32) * bh;
        let end = start + bh;
        let inv_c_dim = batched_inv.dim(1);
        let t_inv = batched_inv
            .slice(&[start, 0, 0], &[end, inv_c_dim, inv_c_dim])
            .reshape(&[b, h, c, c]); // [B, H, C, C]

        let delta_v = ops::matmul(&t_inv, &chunks[ci].beta_v); // [B, H, C, Dv]
        let t_inv_bg = t_inv.multiply(&chunks[ci].beta_gamma_row); // [B, H, C, C]

        inv_data.push(ChunkInvData { delta_v, t_inv_bg });
    }

    // ========================================================================
    // Phase 3: State-dependent sequential loop (N steps, no CPU syncs).
    // ========================================================================
    let mut state = state.clone(); // [B, H, Dv, Dk]
    let mut y_chunks = Vec::with_capacity(n_chunks as usize);

    for ci in 0..n_chunks as usize {
        let chunk = &chunks[ci];
        let inv = &inv_data[ci];

        // State-dependent terms
        let state_t = state.transpose_axes(&[0, 1, 3, 2]); // [B, H, Dk, Dv]
        let ks = ops::matmul(&chunk.k_c, &state_t); // [B, H, C, Dv]

        // delta = T_inv @ beta_v - T_inv_bg @ (K @ S^T)
        let delta_s = ops::matmul(&inv.t_inv_bg, &ks); // [B, H, C, Dv]
        let delta = inv.delta_v.subtract(&delta_s); // [B, H, C, Dv]

        // Inter-chunk output: y_inter = Γ_init * (Q @ S^T)
        let qs = ops::matmul(&chunk.q_c, &state_t); // [B, H, C, Dv]
        let gamma_init_exp = ops::expand_dims(&chunk.gamma_init, -1); // [B, H, C, 1]
        let y_inter = gamma_init_exp.multiply(&qs); // [B, H, C, Dv]

        // Intra-chunk output: y_intra = qk_decay @ δ
        let y_intra = ops::matmul(&chunk.qk_decay, &delta); // [B, H, C, Dv]

        y_chunks.push(y_inter.add(&y_intra)); // [B, H, C, Dv]

        // State propagation: S_{c+1} = Γ_total * S_c + (Γ_last * δ)^T @ K
        let gamma_last_exp = ops::expand_dims(&chunk.gamma_last, -1); // [B, H, C, 1]
        let delta_weighted = gamma_last_exp.multiply(&delta); // [B, H, C, Dv]
        let dw_t = delta_weighted.transpose_axes(&[0, 1, 3, 2]); // [B, H, Dv, C]
        let state_update = ops::matmul(&dw_t, &chunk.k_c); // [B, H, Dv, Dk]

        let gamma_total_exp = chunk.gamma_total.reshape(&[b, h, 1, 1]);
        state = gamma_total_exp.multiply(&state).add(&state_update);
    }

    // Concatenate chunk outputs: [B, H, T_padded, Dv]
    let y_refs: Vec<&Array> = y_chunks.iter().collect();
    let y = ops::concatenate_axis(&y_refs, 2);

    // Trim padding
    let y = if pad_len > 0 {
        y.slice(&[0, 0, 0, 0], &[b, h, t, y.dim(3)])
    } else {
        y
    };

    // Transpose back to [B, T, H, Dv]
    let y = y.transpose_axes(&[0, 2, 1, 3]);

    Ok((y, state))
}

// ============================================================================
// Fused Metal GDN kernel (single kernel launch per layer)
// ============================================================================
//
// Fuses the entire GDN recurrence step into a single Metal dispatch.
// Each thread handles Dk/32 elements of the key dimension, with SIMD
// reductions across the 32-thread group. This eliminates ~15 separate
// MLX op kernel launches per GDN layer per token.
//
// Grid: (32, Dv, B * Hv) — one SIMD group per (batch, value_head, value_dim)
// Threadgroup: (32, 4, 1) — 32 threads = one SIMD group, 4 dv per threadgroup

/// Try the fused Metal GDN kernel. Returns None if conditions not met.
fn try_gdn_metal_kernel(
    q: &Array,
    k: &Array,
    v: &Array,
    g: &Array,
    beta: &Array,
    state: &Array,
    mask: Option<&Array>,
) -> Result<Option<(Array, Array)>, Exception> {
    // Metal kernel requires: no mask, Dk divisible by 32, Dk <= 256, scalar gating
    if mask.is_some() {
        return Ok(None);
    }
    // It is a custom kernel with no VJP: under a gradient trace it fails, and
    // the step with it. The ops path differentiates.
    if super::any_traced(&[q, k, v, g, beta, state]) {
        return Ok(None);
    }
    let dk = q.dim(3) as usize;
    if dk % 32 != 0 || dk > 256 || dk == 0 {
        return Ok(None);
    }
    if g.ndim() != 3 || !crate::inline_array::metal_available() {
        return Ok(None);
    }

    let t = q.dim(1);
    let (y, new_state) = Array::gdn_metal_step(q, k, v, g, beta, state, t);
    Ok(Some((y, new_state)))
}

/// [`gated_delta_update`] from the gates, for a caller that needs them itself
/// (a speculative verify records `g` and `beta` to replay the recurrence from).
///
/// `g` and `beta` are what [`gated_delta_update`] computes from its raw
/// inputs: [`compute_g`] and `sigmoid(b)`. Everything else is the same, the
/// choice of the fused kernel, the chunkwise algorithm or the sequential loop
/// included (see `gated_delta_dispatch`).
pub fn gated_delta_with_gates(
    q: &Array,
    k: &Array,
    v: &Array,
    g: &Array,
    beta: &Array,
    state: &Array,
    mask: Option<&Array>,
) -> Result<(Array, Array), Exception> {
    gated_delta_dispatch(q, k, v, g, beta, state, mask, None)
}

/// Replay the GDN recurrence forward from a saved `initial_state`, returning
/// only the final state (no output `y`).
///
/// This is the speculative-decoding rollback primitive for hybrid models such
/// as Qwen3.5: after a verify pass appends `T_verify` tokens but only `M < T`
/// are accepted, call this with the pre-verify state snapshot and the
/// accepted-prefix slices of `k`, `v`, `g`, `beta` to reconstruct the GDN
/// state at exactly the accepted position. Matches the DFlash reference's
/// `advance_gated_delta_states` helper but reuses the existing Metal kernel +
/// ops path instead of shipping a second kernel.
///
/// # Shapes
/// * `initial_state`: `[B, Hv, Dv, Dk]`
/// * `k`: `[B, T, Hk, Dk]` (GQA-expanded internally)
/// * `v`: `[B, T, Hv, Dv]`
/// * `g`: `[B, T, Hv]`
/// * `beta`: `[B, T, Hv]`
///
/// If `T == 0` the input state is returned unchanged.
pub fn gated_delta_state_advance(
    initial_state: &Array,
    k: &Array,
    v: &Array,
    g: &Array,
    beta: &Array,
) -> Result<Array, Exception> {
    let t = k.dim(1);
    if t == 0 {
        return Ok(initial_state.clone());
    }
    // Fast path: the dedicated state-only Metal kernel (no `q`, no `y`).
    // Preconditions mirror `try_gdn_metal_kernel`: scalar gating, Dk % 32 == 0,
    // Dk <= 256. These match every Qwen3.5 GDN layer today.
    let dk = k.dim(3) as usize;
    if g.ndim() == 3
        && dk > 0
        && dk % 32 == 0
        && dk <= 256
        && crate::inline_array::metal_available()
    {
        return Ok(Array::gdn_metal_state_update(
            k,
            v,
            g,
            beta,
            initial_state,
            t,
        ));
    }
    // Fallback: reuse the full ops-based recurrence and discard `y`. This
    // keeps GQA-expansion, vector gating, and the non-power-of-2 Dk edge
    // cases working without a second code path.
    let (_y, new_state) = gated_delta_ops(k, k, v, g, beta, Some(initial_state), None)?;
    Ok(new_state)
}

/// Chooses how to run the recurrence from what is being asked of it.
///
/// - Nothing differentiated: the fused Metal kernel when it fits (no mask,
///   `Dk % 32 == 0`, `Dk <= 256`, scalar gate).
/// - Longer than a chunk: the chunkwise path, which is differentiable
///   ([`unit_lower_inverse`]) and builds `O(T / C)` graph nodes where the
///   sequential loop builds `O(T)`, each holding a state-sized array for the
///   backward pass.
/// - Otherwise: the sequential ops path.
///
/// Whether autograd is tracing the inputs decides the first step, not a flag:
/// a kernel with no VJP under a trace fails and everything upstream trains on
/// nothing, while a frozen model's forward, traced or not, keeps the kernel.
#[allow(clippy::too_many_arguments)]
fn gated_delta_dispatch(
    q: &Array,
    k: &Array,
    v: &Array,
    g: &Array,
    beta: &Array,
    state: &Array,
    mask: Option<&Array>,
    chunk_size_override: Option<i32>,
) -> Result<(Array, Array), Exception> {
    // Note: `gdn_metal_step` consistently outperforms `gdn_chunk_prefill` by ~5-7x
    // across T ∈ {64, 256, 1024, 4096} (e.g. 0.313 ms vs 2.119 ms at T=64;
    // 3.604 ms vs 19.188 ms at T=4096 on Apple Silicon), so inference dispatch
    // prefers `try_gdn_metal_kernel` directly while `gdn_chunk_kernel::gdn_chunk_prefill`
    // remains available for callers/experiments that invoke it explicitly.
    //
    // `try_gdn_metal_kernel` declines anything autograd is tracing.
    if let Some(result) = try_gdn_metal_kernel(q, k, v, g, beta, state, mask)? {
        return Ok(result);
    }

    let t = q.dim(1);
    if let Some(chunk_size) = resolve_chunk_size_override(chunk_size_override, t)
        && t > chunk_size
    {
        return gated_delta_chunk_ops_impl(q, k, v, g, beta, state, mask, chunk_size);
    }
    gated_delta_ops(q, k, v, g, beta, Some(state), mask)
}

/// Top-level GDN update API.
///
/// Computes the gated delta network recurrence for a sequence of tokens.
/// Handles beta/gate computation from raw inputs and dispatches to the
/// implementation that fits (see `gated_delta_dispatch`): the fused Metal
/// kernel for inference where it applies, the chunkwise parallel algorithm
/// (WY factorization) for sequences longer than a chunk, with or without
/// gradients, and the sequential loop for the rest.
///
/// # Arguments
/// * `q`, `k` - Query/key projections, shape `[B, T, Hk, Dk]`
/// * `v` - Value projection, shape `[B, T, Hv, Dv]`
/// * `a` - Raw gating input, shape `[B, T, Hv]`
/// * `b` - Raw beta input, shape `[B, T, Hv]`
/// * `a_log` - Log decay rates, shape `[Hv]`
/// * `dt_bias` - Learnable bias, shape `[Hv]`
/// * `state` - Optional initial state `[B, Hv, Dv, Dk]`
/// * `mask` - Optional mask `[B, T]`
///
/// # Returns
/// (output `[B, T, Hv, Dv]`, final_state `[B, Hv, Dv, Dk]`)
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_update(
    q: &Array,
    k: &Array,
    v: &Array,
    a: &Array,
    b: &Array,
    a_log: &Array,
    dt_bias: &Array,
    state: Option<&Array>,
    mask: Option<&Array>,
) -> Result<(Array, Array), Exception> {
    gated_delta_update_with_chunk_size_override(q, k, v, a, b, a_log, dt_bias, state, mask, None)
}

/// Variant of [`gated_delta_update`] that allows benchmarking or forcing a
/// specific prefill chunk size.
///
/// `chunk_size_override` semantics:
/// - `None`: use the configured runtime default (`PMETAL_GDN_CHUNK_SIZE`, else 64, or 128 from 512 tokens)
/// - `Some(n > 0)`: force chunking with size `n` (clamped to 16..=512)
/// - `Some(0)` or negative: force the sequential path even for long prompts
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_update_with_chunk_size_override(
    q: &Array,
    k: &Array,
    v: &Array,
    a: &Array,
    b: &Array,
    a_log: &Array,
    dt_bias: &Array,
    state: Option<&Array>,
    mask: Option<&Array>,
    chunk_size_override: Option<i32>,
) -> Result<(Array, Array), Exception> {
    // beta = sigmoid(b)
    let beta = b.sigmoid();

    // g = compute_g(A_log, a, dt_bias)
    let g = compute_g(a_log, a, dt_bias)?;

    // Initialize state if needed
    let init_state;
    let state_ref = match state {
        Some(s) => s,
        None => {
            let b_dim = q.dim(0);
            let dk = q.dim(3);
            let hv = v.dim(2);
            let dv = v.dim(3);
            init_state = ops::zeros(&[b_dim, hv, dv, dk], q.dtype());
            &init_state
        }
    };

    gated_delta_dispatch(q, k, v, &g, &beta, state_ref, mask, chunk_size_override)
}

#[cfg(test)]
#[path = "gated_delta_tests.rs"]
mod tests;
