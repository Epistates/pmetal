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

    // Transpose to [B, H, T_padded, D] and chunk into [B, H, N, C, ...]
    let q = q
        .transpose_axes(&[0, 2, 1, 3])
        .reshape(&[b, h, n_chunks, c, dk]); // [B, H, N, C, Dk]
    let k = k
        .transpose_axes(&[0, 2, 1, 3])
        .reshape(&[b, h, n_chunks, c, dk]); // [B, H, N, C, Dk]
    let v = v
        .transpose_axes(&[0, 2, 1, 3])
        .reshape(&[b, h, n_chunks, c, dv]); // [B, H, N, C, Dv]
    let g = g.transpose_axes(&[0, 2, 1]).reshape(&[b, h, n_chunks, c]); // [B, H, N, C]
    let beta = beta
        .transpose_axes(&[0, 2, 1])
        .reshape(&[b, h, n_chunks, c]); // [B, H, N, C]

    let eye_c = ops::eye(c, Dtype::Float32); // [C, C]

    // ========================================================================
    // Phase 1 (batched across all N chunks): decay matrices, WY system,
    //          and state-independent factors.
    // ========================================================================
    let log_g = ops::maximum(&g.log(), &Array::from_f32(-30.0)); // [B, H, N, C]
    let cs = log_g.cumsum(-1); // [B, H, N, C]
    let decay = chunk_decay_matrix(&log_g)?; // [B, H, N, C, C]

    let gamma_init = cs.exp(); // [B, H, N, C]
    let cs_last = cs.slice(&[0, 0, 0, c - 1], &[b, h, n_chunks, c]); // [B, H, N, 1]
    let gamma_total = cs_last.exp(); // [B, H, N, 1]
    let gamma_last = cs_last.subtract(&cs).exp(); // [B, H, N, C]

    let k_t = k.transpose_axes(&[0, 1, 2, 4, 3]); // [B, H, N, Dk, C]
    let kk_t = ops::matmul(&k, &k_t); // [B, H, N, C, C]
    let beta_col = ops::expand_dims(&beta, -1); // [B, H, N, C, 1]
    let a_mat = ops::tril(&beta_col.multiply(&decay).multiply(&kk_t), -1);
    let i_plus_a = a_mat.add(&eye_c); // [B, H, N, C, C]

    let beta_v = beta_col.multiply(&v); // [B, H, N, C, Dv]
    let beta_gamma_row = ops::expand_dims(&beta.multiply(&gamma_init), -2); // [B, H, N, 1, C]
    let k_last = ops::expand_dims(&gamma_last, -1).multiply(&k); // [B, H, N, C, Dk]
    let q_scaled = ops::expand_dims(&gamma_init, -1).multiply(&q); // [B, H, N, C, Dk]
    let qk_decay = ops::tril(&decay.multiply(&ops::matmul(&q, &k_t)), 0); // [B, H, N, C, C]

    // ========================================================================
    // Phase 2 (batched across all N chunks): WY inverse, u, w.
    // ========================================================================
    let t_inv = unit_lower_inverse(&i_plus_a); // [B, H, N, C, C]
    let u = ops::matmul(&t_inv, &beta_v); // [B, H, N, C, Dv]
    let w = ops::matmul(&t_inv.multiply(&beta_gamma_row), &k); // [B, H, N, C, Dk]

    // ========================================================================
    // Phase 3: Compute incoming state S_c for every chunk and final state S_N.
    //
    // Stage 2 (gated): O(log N) Blelloch work-efficient parallel scan over
    //   M_c = gamma_total_c * I - w_c^T @ k_last_c   [B, H, N, Dk, Dk]
    //   B_c = u_c^T @ k_last_c                       [B, H, N, Dv, Dk]
    // where S_{c+1} = S_c @ M_c + B_c.
    //
    // Stage 1 (default): sequential 2 matmuls/chunk:
    //   v_new_c = u_c - w_c @ S_c^T
    //   S_{c+1} = gamma_total_c * S_c + v_new_c^T @ k_last_c
    // ========================================================================
    let use_blelloch = n_chunks >= 8
        && dk <= 128
        && (b as i64 * h as i64 * n_chunks as i64 * dk as i64 * dk as i64) <= 64_000_000;

    let (s_in_all, v_new_all, final_state) = if use_blelloch {
        let eye_dk = ops::eye(dk, Dtype::Float32); // [Dk, Dk]
        let w_t = w.transpose_axes(&[0, 1, 2, 4, 3]); // [B, H, N, Dk, C]
        let u_t = u.transpose_axes(&[0, 1, 2, 4, 3]); // [B, H, N, Dv, C]
        let gamma_exp = ops::expand_dims(&gamma_total, -1); // [B, H, N, 1, 1]
        let m_all = gamma_exp
            .multiply(&eye_dk)
            .subtract(&ops::matmul(&w_t, &k_last)); // [B, H, N, Dk, Dk]
        let b_all = ops::matmul(&u_t, &k_last); // [B, H, N, Dv, Dk]

        let (s_in_all, final_state) = blelloch_affine_scan(state, &m_all, &b_all, &eye_dk);
        let s_in_t = s_in_all.transpose_axes(&[0, 1, 2, 4, 3]); // [B, H, N, Dk, Dv]
        let v_new_all = u.subtract(&ops::matmul(&w, &s_in_t)); // [B, H, N, C, Dv]
        (s_in_all, v_new_all, final_state)
    } else {
        let mut cur_state = state.clone(); // [B, H, Dv, Dk]
        let mut s_in_list = Vec::with_capacity(n_chunks as usize);
        let mut v_new_list = Vec::with_capacity(n_chunks as usize);

        for ci in 0..n_chunks {
            let next_ci = ci + 1;
            let u_c = u
                .slice(&[0, 0, ci, 0, 0], &[b, h, next_ci, c, dv])
                .squeeze(2); // [B, H, C, Dv]
            let w_c = w
                .slice(&[0, 0, ci, 0, 0], &[b, h, next_ci, c, dk])
                .squeeze(2); // [B, H, C, Dk]
            let k_last_c = k_last
                .slice(&[0, 0, ci, 0, 0], &[b, h, next_ci, c, dk])
                .squeeze(2); // [B, H, C, Dk]
            let gt_c = gamma_total
                .slice(&[0, 0, ci, 0], &[b, h, next_ci, 1])
                .reshape(&[b, h, 1, 1]);

            s_in_list.push(cur_state.clone());

            let state_t = cur_state.transpose_axes(&[0, 1, 3, 2]); // [B, H, Dk, Dv]
            let v_new_c = u_c.subtract(&ops::matmul(&w_c, &state_t)); // [B, H, C, Dv]
            let v_new_t = v_new_c.transpose_axes(&[0, 1, 3, 2]); // [B, H, Dv, C]
            cur_state = gt_c
                .multiply(&cur_state)
                .add(&ops::matmul(&v_new_t, &k_last_c));

            v_new_list.push(v_new_c);
        }

        let s_in_all = ops::stack_axis(&s_in_list, 2); // [B, H, N, Dv, Dk]
        let v_new_all = ops::stack_axis(&v_new_list, 2); // [B, H, N, C, Dv]
        (s_in_all, v_new_all, cur_state)
    };

    // ========================================================================
    // Phase 4 (batched across all N chunks): inter-chunk and intra-chunk output.
    // ========================================================================
    let s_in_t = s_in_all.transpose_axes(&[0, 1, 2, 4, 3]); // [B, H, N, Dk, Dv]
    let y_inter = ops::matmul(&q_scaled, &s_in_t); // [B, H, N, C, Dv]
    let y_intra = ops::matmul(&qk_decay, &v_new_all); // [B, H, N, C, Dv]
    let y = y_inter.add(&y_intra).reshape(&[b, h, t_padded, dv]);

    // Trim padding
    let y = if pad_len > 0 {
        y.slice(&[0, 0, 0, 0], &[b, h, t, dv])
    } else {
        y
    };

    // Transpose back to [B, T, H, Dv]
    let y = y.transpose_axes(&[0, 2, 1, 3]);

    Ok((y, final_state))
}

/// Compute the causal lower-triangular decay-weighted matmul for 4D KDA:
///
/// ```text
/// M[i, j] = Σ_d lhs[i, d] · exp(cs_g[i, d] - cs_g[j, d]) · k[j, d]   (i > j)
/// M[i, i] = Σ_d lhs[i, d] · k[i, d]                                  (if include_diag)
/// M[i, j] = 0                                                        (i < j)
/// ```
///
/// Uses an exact `log₂(C)` dyadic block decomposition anchored at the end of
/// each left sub-block so every exponent is `<= 0` when `g_log <= 0` — zero
/// overflow, zero `0 · inf = NaN`, `O(C² Dk)` work, no `[C, C, Dk]` allocation,
/// and exact autograd VJP through standard ops.
fn kda_causal_decay_matmul(lhs: &Array, k: &Array, cs_g: &Array, include_diag: bool) -> Array {
    let b = lhs.dim(0);
    let h = lhs.dim(1);
    let n = lhs.dim(2);
    let c = lhs.dim(3);
    let dk = lhs.dim(4);
    debug_assert!(c > 0 && (c as usize).is_power_of_two());

    let mut diag_blocks = if include_diag {
        lhs.multiply(k)
            .sum_axis(-1, false)
            .reshape(&[b, h, n, c, 1, 1])
    } else {
        ops::zeros(&[b, h, n, c, 1, 1], Dtype::Float32)
    };

    let mut s = 1_i32;
    while s < c {
        let n_pairs = c / (2 * s);
        let top_left = diag_blocks
            .reshape(&[b, h, n, n_pairs, 2, s, s])
            .slice(&[0, 0, 0, 0, 0, 0, 0], &[b, h, n, n_pairs, 1, s, s])
            .squeeze(4);
        let bot_right = diag_blocks
            .reshape(&[b, h, n, n_pairs, 2, s, s])
            .slice(&[0, 0, 0, 0, 1, 0, 0], &[b, h, n, n_pairs, 2, s, s])
            .squeeze(4);

        let lhs_p = lhs.reshape(&[b, h, n, n_pairs, 2, s, dk]);
        let k_p = k.reshape(&[b, h, n, n_pairs, 2, s, dk]);
        let g_p = cs_g.reshape(&[b, h, n, n_pairs, 2, s, dk]);

        let g_left = g_p
            .slice(&[0, 0, 0, 0, 0, 0, 0], &[b, h, n, n_pairs, 1, s, dk])
            .squeeze(4);
        let g_right = g_p
            .slice(&[0, 0, 0, 0, 1, 0, 0], &[b, h, n, n_pairs, 2, s, dk])
            .squeeze(4);
        let anchor = g_left.slice(&[0, 0, 0, 0, s - 1, 0], &[b, h, n, n_pairs, s, dk]);

        let lhs_right = lhs_p
            .slice(&[0, 0, 0, 0, 1, 0, 0], &[b, h, n, n_pairs, 2, s, dk])
            .squeeze(4);
        let k_left = k_p
            .slice(&[0, 0, 0, 0, 0, 0, 0], &[b, h, n, n_pairs, 1, s, dk])
            .squeeze(4);

        // With g_log <= 0, cs_g is non-increasing so both differences are <= 0.
        let lhs_r_scaled = lhs_right.multiply(&g_right.subtract(&anchor).exp());
        let k_l_scaled = k_left.multiply(&anchor.subtract(&g_left).exp());
        let bot_left = ops::matmul(
            &lhs_r_scaled,
            &k_l_scaled.transpose_axes(&[0, 1, 2, 3, 5, 4]),
        );

        let top_right = ops::zeros(&[b, h, n, n_pairs, s, s], Dtype::Float32);
        let top = ops::concatenate_axis(&[&top_left, &top_right], -1);
        let bot = ops::concatenate_axis(&[&bot_left, &bot_right], -1);
        diag_blocks = ops::concatenate_axis(&[&top, &bot], -2);
        s *= 2;
    }

    diag_blocks.squeeze(3) // [B, H, N, C, C]
}

/// Chunkwise parallel Kimi Delta Attention (4D per-channel diagonal decay).
///
/// Handles per-key-dimension log-decay `g_log: [B, T, Hv, Dk]` (with
/// `beta: [B, T, Hv]`) using the WY factorization over chunks of size `C`
/// (rounded up to a power of 2 in `16..=512`), exact dyadic intra-chunk decay
/// matmuls (overflow-free for any `g_log <= 0`), and inter-chunk state
/// propagation (with Blelloch parallel scan when `N >= 8`).
///
/// # Arguments
/// * `q`, `k` - Shape `[B, T, Hk, Dk]` (GQA expanded internally)
/// * `v` - Shape `[B, T, Hv, Dv]`
/// * `g_log` - Log-space per-channel decay, shape `[B, T, Hv, Dk]` (`g = exp(g_log)`)
/// * `beta` - Beta gate, shape `[B, T, Hv]`
/// * `state` - Initial state `[B, Hv, Dv, Dk]`
/// * `mask` - Optional mask `[B, T]` (1=valid, 0=padded)
#[allow(clippy::too_many_arguments)]
fn gated_delta_kda_chunk_ops(
    q: &Array,
    k: &Array,
    v: &Array,
    g_log: &Array,
    beta: &Array,
    state: &Array,
    mask: Option<&Array>,
    chunk_size: i32,
) -> Result<(Array, Array), Exception> {
    if needs_widening(&[q, k, v, g_log, beta], Some(state)) {
        let (y, new_state) = gated_delta_kda_chunk_ops(
            &to_f32(q),
            &to_f32(k),
            &to_f32(v),
            &to_f32(g_log),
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
    let c = (sanitize_gdn_chunk_size(chunk_size) as usize)
        .next_power_of_two()
        .min(512) as i32;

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

    // Apply mask: g_log=0 (no decay) and beta=0 (no update) for masked positions
    let (g_log, beta) = if let Some(mask) = mask {
        let mask_exp_3d = ops::expand_dims(mask, -1); // [B, T, 1]
        let mask_exp_4d = ops::expand_dims(&mask_exp_3d, -1); // [B, T, 1, 1]
        let zeros_g = ops::zeros(g_log.shape(), g_log.dtype());
        let zeros_b = ops::zeros(beta.shape(), beta.dtype());
        let g_log = ops::where_fn(&mask_exp_4d, g_log, &zeros_g);
        let beta = ops::where_fn(&mask_exp_3d, beta, &zeros_b);
        (g_log, beta)
    } else {
        (g_log.clone(), beta.clone())
    };

    // Pad T to be divisible by C if needed
    let pad_len = (c - (t % c)) % c;
    let t_padded = t + pad_len;
    let n_chunks = t_padded / c;

    let (q, k, v, g_log, beta) = if pad_len > 0 {
        let q_pad = ops::zeros(&[b, pad_len, h, dk], q.dtype());
        let k_pad = ops::zeros(&[b, pad_len, h, dk], k.dtype());
        let v_pad = ops::zeros(&[b, pad_len, h, dv], v.dtype());
        let g_pad = ops::zeros(&[b, pad_len, h, dk], g_log.dtype());
        let beta_pad = ops::zeros(&[b, pad_len, h], beta.dtype());

        let q = ops::concatenate_axis(&[q, &q_pad], 1);
        let k = ops::concatenate_axis(&[k, &k_pad], 1);
        let v = ops::concatenate_axis(&[v, &v_pad], 1);
        let g_log = ops::concatenate_axis(&[&g_log, &g_pad], 1);
        let beta = ops::concatenate_axis(&[&beta, &beta_pad], 1);
        (q, k, v, g_log, beta)
    } else {
        (q.clone(), k.clone(), v.clone(), g_log, beta)
    };

    // Transpose to [B, H, T_padded, ...] and chunk into [B, H, N, C, ...]
    let q = q
        .transpose_axes(&[0, 2, 1, 3])
        .reshape(&[b, h, n_chunks, c, dk]);
    let k = k
        .transpose_axes(&[0, 2, 1, 3])
        .reshape(&[b, h, n_chunks, c, dk]);
    let v = v
        .transpose_axes(&[0, 2, 1, 3])
        .reshape(&[b, h, n_chunks, c, dv]);
    let g_log = g_log
        .transpose_axes(&[0, 2, 1, 3])
        .reshape(&[b, h, n_chunks, c, dk]);
    let beta = beta
        .transpose_axes(&[0, 2, 1])
        .reshape(&[b, h, n_chunks, c]);

    let eye_c = ops::eye(c, Dtype::Float32);

    // Phase 1: per-channel cumulative log-decay and dyadic decay matmuls
    let cs = g_log.cumsum(-2); // [B, H, N, C, Dk]
    let gamma_init = cs.exp(); // [B, H, N, C, Dk]
    let cs_last = cs.slice(&[0, 0, 0, c - 1, 0], &[b, h, n_chunks, c, dk]); // [B, H, N, 1, Dk]
    let gamma_total = cs_last.exp(); // [B, H, N, 1, Dk]
    let gamma_last = cs_last.subtract(&cs).exp(); // [B, H, N, C, Dk]

    let beta_col = ops::expand_dims(&beta, -1); // [B, H, N, C, 1]
    let kk_decay = kda_causal_decay_matmul(&k, &k, &cs, false); // [B, H, N, C, C]
    let a_mat = beta_col.multiply(&kk_decay);
    let i_plus_a = a_mat.add(&eye_c);

    let beta_v = beta_col.multiply(&v); // [B, H, N, C, Dv]
    let k_init = gamma_init.multiply(&k); // [B, H, N, C, Dk]
    let k_last = gamma_last.multiply(&k); // [B, H, N, C, Dk]
    let q_scaled = gamma_init.multiply(&q); // [B, H, N, C, Dk]
    let qk_decay = kda_causal_decay_matmul(&q, &k, &cs, true); // [B, H, N, C, C]

    // Phase 2: WY inverse, u, w
    let t_inv = unit_lower_inverse(&i_plus_a); // [B, H, N, C, C]
    let u = ops::matmul(&t_inv, &beta_v); // [B, H, N, C, Dv]
    let w = ops::matmul(&t_inv, &beta_col.multiply(&k_init)); // [B, H, N, C, Dk]

    // Phase 3: inter-chunk state propagation
    let use_blelloch = n_chunks >= 8
        && dk <= 128
        && (b as i64 * h as i64 * n_chunks as i64 * dk as i64 * dk as i64) <= 64_000_000;

    let (s_in_all, v_new_all, final_state) = if use_blelloch {
        let eye_dk = ops::eye(dk, Dtype::Float32); // [Dk, Dk]
        let w_t = w.transpose_axes(&[0, 1, 2, 4, 3]); // [B, H, N, Dk, C]
        let u_t = u.transpose_axes(&[0, 1, 2, 4, 3]); // [B, H, N, Dv, C]
        // gamma_total [B, H, N, 1, Dk] * eye_dk [Dk, Dk] => diag(gamma_total) [B, H, N, Dk, Dk]
        let m_all = gamma_total
            .multiply(&eye_dk)
            .subtract(&ops::matmul(&w_t, &k_last));
        let b_all = ops::matmul(&u_t, &k_last); // [B, H, N, Dv, Dk]

        let (s_in_all, final_state) = blelloch_affine_scan(state, &m_all, &b_all, &eye_dk);
        let s_in_t = s_in_all.transpose_axes(&[0, 1, 2, 4, 3]); // [B, H, N, Dk, Dv]
        let v_new_all = u.subtract(&ops::matmul(&w, &s_in_t)); // [B, H, N, C, Dv]
        (s_in_all, v_new_all, final_state)
    } else {
        let mut cur_state = state.clone(); // [B, H, Dv, Dk]
        let mut s_in_list = Vec::with_capacity(n_chunks as usize);
        let mut v_new_list = Vec::with_capacity(n_chunks as usize);

        for ci in 0..n_chunks {
            let next_ci = ci + 1;
            let u_c = u
                .slice(&[0, 0, ci, 0, 0], &[b, h, next_ci, c, dv])
                .squeeze(2); // [B, H, C, Dv]
            let w_c = w
                .slice(&[0, 0, ci, 0, 0], &[b, h, next_ci, c, dk])
                .squeeze(2); // [B, H, C, Dk]
            let k_last_c = k_last
                .slice(&[0, 0, ci, 0, 0], &[b, h, next_ci, c, dk])
                .squeeze(2); // [B, H, C, Dk]
            let gt_c = gamma_total.slice(&[0, 0, ci, 0, 0], &[b, h, next_ci, 1, dk]);
            let gt_c = gt_c.reshape(&[b, h, 1, dk]); // [B, H, 1, Dk]

            s_in_list.push(cur_state.clone());

            let state_t = cur_state.transpose_axes(&[0, 1, 3, 2]); // [B, H, Dk, Dv]
            let v_new_c = u_c.subtract(&ops::matmul(&w_c, &state_t)); // [B, H, C, Dv]
            let v_new_t = v_new_c.transpose_axes(&[0, 1, 3, 2]); // [B, H, Dv, C]
            cur_state = gt_c
                .multiply(&cur_state)
                .add(&ops::matmul(&v_new_t, &k_last_c));

            v_new_list.push(v_new_c);
        }

        let s_in_all = ops::stack_axis(&s_in_list, 2); // [B, H, N, Dv, Dk]
        let v_new_all = ops::stack_axis(&v_new_list, 2); // [B, H, N, C, Dv]
        (s_in_all, v_new_all, cur_state)
    };

    // Phase 4: inter-chunk and intra-chunk output
    let s_in_t = s_in_all.transpose_axes(&[0, 1, 2, 4, 3]); // [B, H, N, Dk, Dv]
    let y_inter = ops::matmul(&q_scaled, &s_in_t); // [B, H, N, C, Dv]
    let y_intra = ops::matmul(&qk_decay, &v_new_all); // [B, H, N, C, Dv]
    let y = y_inter.add(&y_intra).reshape(&[b, h, t_padded, dv]);

    let y = if pad_len > 0 {
        y.slice(&[0, 0, 0, 0], &[b, h, t, dv])
    } else {
        y
    };

    Ok((y.transpose_axes(&[0, 2, 1, 3]), final_state))
}

/// Top-level Kimi Delta Attention (KDA) update accepting precomputed 4D
/// log-decay `g_log: [B, T, Hv, Dk]` and `beta: [B, T, Hv]`.
///
/// Dispatches to the chunkwise parallel 4D KDA algorithm when `T` exceeds the
/// runtime chunk size, and to the sequential/decode recurrence otherwise.
///
/// # Arguments
/// * `q`, `k` - Query/key projections, shape `[B, T, Hk, Dk]`
/// * `v` - Value projection, shape `[B, T, Hv, Dv]`
/// * `g_log` - Per-channel log-space decay (`g = exp(g_log)`), shape `[B, T, Hv, Dk]`
/// * `beta` - Beta gate (already sigmoid'd), shape `[B, T, Hv]`
/// * `state` - Optional initial state `[B, Hv, Dv, Dk]`
/// * `mask` - Optional mask `[B, T]`
///
/// # Returns
/// (output `[B, T, Hv, Dv]`, final_state `[B, Hv, Dv, Dk]`)
pub fn kimi_delta_attention_update(
    q: &Array,
    k: &Array,
    v: &Array,
    g_log: &Array,
    beta: &Array,
    state: Option<&Array>,
    mask: Option<&Array>,
) -> Result<(Array, Array), Exception> {
    if g_log.ndim() != 4 {
        return Err(Exception::custom(format!(
            "kimi_delta_attention_update expects 4D g_log [B, T, Hv, Dk], got {:?}",
            g_log.shape()
        )));
    }
    if beta.ndim() != 3 {
        return Err(Exception::custom(format!(
            "kimi_delta_attention_update expects 3D beta [B, T, Hv], got {:?}",
            beta.shape()
        )));
    }

    let init_state;
    let state_ref = match state {
        Some(s) => s,
        None => {
            init_state = ops::zeros(&[q.dim(0), v.dim(2), v.dim(3), q.dim(3)], q.dtype());
            &init_state
        }
    };

    let t = q.dim(1);
    if let Some(chunk_size) = resolve_chunk_size_override(None, t)
        && t > chunk_size
    {
        return gated_delta_kda_chunk_ops(q, k, v, g_log, beta, state_ref, mask, chunk_size);
    }

    let g = g_log.exp();
    gated_delta_ops(q, k, v, &g, beta, Some(state_ref), mask)
}

/// Work-efficient `O(N)` work, `O(log N)` depth Blelloch parallel exclusive
/// prefix scan for the affine state recurrence:
///
/// ```text
/// S_{c+1} = S_c @ M_c + B_c    (c = 0..N)
/// ```
///
/// Returns `(S_in, S_N)` where `S_in` has shape `[B, H, N, Dv, Dk]` containing
/// `[S_0, S_1, ..., S_{N-1}]` and `S_N` has shape `[B, H, Dv, Dk]`.
fn blelloch_affine_scan(
    s_init: &Array,
    m: &Array,
    b_term: &Array,
    eye_dk: &Array,
) -> (Array, Array) {
    let b = m.dim(0);
    let h = m.dim(1);
    let n = m.dim(2);
    let dk = m.dim(3);
    let dv = b_term.dim(3);

    // Pad chunk axis up to next power of 2 with identity (I, 0).
    let p = (n as usize).next_power_of_two() as i32;
    let (mut m_cur, mut b_cur) = if p > n {
        let pad = p - n;
        let m_pad = ops::broadcast_to(eye_dk, &[b, h, pad, dk, dk]);
        let b_pad = ops::zeros(&[b, h, pad, dv, dk], Dtype::Float32);
        (
            ops::concatenate_axis(&[m, &m_pad], 2),
            ops::concatenate_axis(&[b_term, &b_pad], 2),
        )
    } else {
        (m.clone(), b_term.clone())
    };

    // Upsweep: reduce adjacent pairs, saving left children for the downsweep.
    let mut left_children: Vec<(Array, Array)> = Vec::new();
    let mut cur_len = p;
    while cur_len > 1 {
        let half = cur_len / 2;
        let m_even = m_cur
            .reshape(&[b, h, half, 2, dk, dk])
            .slice(&[0, 0, 0, 0, 0, 0], &[b, h, half, 1, dk, dk])
            .squeeze(3);
        let m_odd = m_cur
            .reshape(&[b, h, half, 2, dk, dk])
            .slice(&[0, 0, 0, 1, 0, 0], &[b, h, half, 2, dk, dk])
            .squeeze(3);
        let b_even = b_cur
            .reshape(&[b, h, half, 2, dv, dk])
            .slice(&[0, 0, 0, 0, 0, 0], &[b, h, half, 1, dv, dk])
            .squeeze(3);
        let b_odd = b_cur
            .reshape(&[b, h, half, 2, dv, dk])
            .slice(&[0, 0, 0, 1, 0, 0], &[b, h, half, 2, dv, dk])
            .squeeze(3);

        m_cur = ops::matmul(&m_even, &m_odd);
        b_cur = ops::matmul(&b_even, &m_odd).add(&b_odd);
        left_children.push((m_even, b_even));
        cur_len = half;
    }

    // Final state after all chunks (identity padding leaves the root exact).
    let s_root = ops::expand_dims(s_init, 2); // [B, H, 1, Dv, Dk]
    let final_state = ops::matmul(&s_root, &m_cur).add(&b_cur).squeeze(2); // [B, H, Dv, Dk]

    // Downsweep: propagate incoming states S directly (avoids M-M matmuls).
    let mut s_cur = s_root; // [B, H, 1, Dv, Dk]
    while let Some((m_left, b_left)) = left_children.pop() {
        let s_right = ops::matmul(&s_cur, &m_left).add(&b_left);
        let cur_half = s_cur.dim(2);
        s_cur = ops::stack_axis(&[s_cur, s_right], 3).reshape(&[b, h, cur_half * 2, dv, dk]);
    }

    let s_in_all = if p > n {
        s_cur.slice(&[0, 0, 0, 0, 0], &[b, h, n, dv, dk])
    } else {
        s_cur
    };
    (s_in_all, final_state)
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
        if g.ndim() == 3 {
            return gated_delta_chunk_ops_impl(q, k, v, g, beta, state, mask, chunk_size);
        }
        if g.ndim() == 4 {
            let g_log = ops::maximum(&g.log(), &Array::from_f32(-30.0));
            return gated_delta_kda_chunk_ops(q, k, v, &g_log, beta, state, mask, chunk_size);
        }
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
