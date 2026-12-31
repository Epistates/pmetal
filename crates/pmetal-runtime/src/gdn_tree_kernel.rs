//! Single-pass hybrid GDN + causal depthwise conv1d tree-verification kernels.
//!
//! During wide-tree speculative decoding (DDTree) on hybrid architectures such
//! as Qwen3.5, every candidate node `t` in the `[1, N, ...]` tree block attends
//! strictly along its ancestor chain (`parents[t]`, topological order with
//! `parents[0] == -1`). These kernels evaluate the entire tree in one Metal
//! dispatch while storing branch intermediate GDN states in threadgroup SRAM,
//! leaving the pre-tree cache untouched until the caller commits only along the
//! accepted path.

use crate::InlineArray;
use crate::compat::{Dtype, ops};
use crate::error::{RuntimeError, RuntimeResult};
use crate::{MetalKernel, TemplateArg};
use std::sync::OnceLock;

/// Apple Silicon per-threadgroup shared memory budget (32 KiB).
const MAX_TG_SRAM_BYTES: usize = 32_768;

const HEADER: &str = r#"
#pragma METAL fp contract(off)
"#;

const CONV1D_TREE_SILU_SOURCE: &str = r#"
    uint ch = thread_position_in_grid.x;
    uint node = thread_position_in_grid.y;
    uint n_nodes = uint(parents_shape[0]);

    int node_rows[CK];
    if constexpr (SIMD_ANCESTORS == 1) {
        // Every lane in a full 32-lane simdgroup executes simd_shuffle
        // unconditionally before the bounds check (caller ensures CD % 32 == 0
        // and N <= 32), mirroring uzu's ConvAncestors register chain.
        int lane = int(thread_index_in_simdgroup);
        int lane_parent = (lane < int(n_nodes)) ? parents[lane] : -1;
        int ancestors[CK - 1];
        ancestors[0] = lane_parent;
        for (int tap = 1; tap < CK - 1; ++tap) {
            int row = ancestors[tap - 1];
            int next_parent = simd_shuffle(lane_parent, ushort(max(row, 0)));
            ancestors[tap] = (row >= 0) ? next_parent : (row - 1);
        }
        ushort tok = ushort(min(node, 31u));
        node_rows[CK - 1] = int(node);
        for (int tap = 0; tap < CK - 1; ++tap) {
            node_rows[CK - 2 - tap] = simd_shuffle(ancestors[tap], tok);
        }
    }

    if (ch >= uint(CD) || node >= n_nodes) {
        return;
    }

    float acc = 0.0f;
    if constexpr (SIMD_ANCESTORS == 1) {
        for (int tap = CK - 1; tap >= 0; --tap) {
            int row = node_rows[tap];
            float x_val = 0.0f;
            if (row >= 0) {
                x_val = static_cast<float>(qkv[uint(row) * uint(CD) + ch]);
            } else {
                int state_idx = (CK - 1) + row;
                if (state_idx >= 0) {
                    x_val = static_cast<float>(conv_state[uint(state_idx) * uint(CD) + ch]);
                }
            }
            acc += x_val * static_cast<float>(weight[ch * uint(CK) + uint(tap)]);
        }
    } else {
        int cur = int(node);
        int past_root = 0;
        for (int step = 0; step < CK; ++step) {
            int tap = CK - 1 - step;
            float x_val = 0.0f;
            if (cur >= 0) {
                x_val = static_cast<float>(qkv[uint(cur) * uint(CD) + ch]);
                cur = parents[cur];
            } else {
                int state_idx = (CK - 1) - 1 - past_root;
                if (state_idx >= 0) {
                    x_val = static_cast<float>(conv_state[uint(state_idx) * uint(CD) + ch]);
                }
                past_root += 1;
            }
            acc += x_val * static_cast<float>(weight[ch * uint(CK) + uint(tap)]);
        }
    }
    float silu = (acc >= 0.0f)
        ? (acc / (1.0f + exp(-acc)))
        : (acc * exp(acc) / (1.0f + exp(acc)));
    out[node * uint(CD) + ch] = static_cast<T>(silu);
"#;

const GDN_TREE_VERIFY_SOURCE: &str = r#"
    constexpr int n_per_t = Dk / 32;
    threadgroup float tg_states[N_CAP * Dk];
    int n_nodes = params[0];
    uint dk_idx = thread_position_in_threadgroup.x;
    uint dv_idx = thread_position_in_grid.y;
    uint hv_idx = thread_position_in_grid.z;
    if (dv_idx >= uint(Dv) || hv_idx >= uint(Hv)) {
        return;
    }
    uint hk_idx = hv_idx / (uint(Hv) / uint(Hk));
    uint state_base = (hv_idx * uint(Dv) + dv_idx) * uint(Dk);
    float init_state[n_per_t];
    for (int i = 0; i < n_per_t; ++i) {
        init_state[i] = static_cast<float>(state_in[state_base + uint(n_per_t * int(dk_idx) + i)]);
    }
    for (int t = 0; t < n_nodes; ++t) {
        if constexpr (USE_ALIVE == 1) {
            if (alive[t] == 0) {
                if (thread_index_in_simdgroup == 0) {
                    y[(t * Hv + int(hv_idx)) * Dv + int(dv_idx)] = static_cast<InT>(0.0f);
                }
                continue;
            }
        }
        int p = parents[t];
        float st[n_per_t];
        if (p < 0) {
            for (int i = 0; i < n_per_t; ++i) {
                st[i] = init_state[i];
            }
        } else {
            for (int i = 0; i < n_per_t; ++i) {
                st[i] = tg_states[p * Dk + n_per_t * int(dk_idx) + i];
            }
        }
        int qk_base = (t * Hk + int(hk_idx)) * Dk;
        float v_val = static_cast<float>(v[(t * Hv + int(hv_idx)) * Dv + int(dv_idx)]);
        float g_val = static_cast<float>(g[t * Hv + int(hv_idx)]);
        float beta_val = static_cast<float>(beta[t * Hv + int(hv_idx)]);
        float kv_mem = 0.0f;
        for (int i = 0; i < n_per_t; ++i) {
            int s_idx = n_per_t * int(dk_idx) + i;
            st[i] = st[i] * g_val;
            kv_mem += st[i] * static_cast<float>(k[qk_base + s_idx]);
        }
        kv_mem = simd_sum(kv_mem);
        float delta = (v_val - kv_mem) * beta_val;
        float out_val = 0.0f;
        for (int i = 0; i < n_per_t; ++i) {
            int s_idx = n_per_t * int(dk_idx) + i;
            st[i] = st[i] + static_cast<float>(k[qk_base + s_idx]) * delta;
            tg_states[t * Dk + s_idx] = st[i];
            out_val += st[i] * static_cast<float>(q[qk_base + s_idx]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        out_val = simd_sum(out_val);
        if (thread_index_in_simdgroup == 0) {
            y[(t * Hv + int(hv_idx)) * Dv + int(dv_idx)] = static_cast<InT>(out_val);
        }
    }
"#;

fn conv1d_tree_silu_kernel() -> &'static MetalKernel {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::new(
            "pmetal_conv1d_tree_silu",
            &["conv_state", "qkv", "weight", "parents"],
            &["out"],
            CONV1D_TREE_SILU_SOURCE,
            HEADER,
        )
        .expect("conv1d_tree_silu Metal kernel source has no NUL byte")
    })
}

fn gdn_tree_verify_kernel() -> &'static MetalKernel {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::new(
            "pmetal_gdn_tree_verify",
            &[
                "q", "k", "v", "g", "beta", "state_in", "parents", "params", "alive",
            ],
            &["y"],
            GDN_TREE_VERIFY_SOURCE,
            HEADER,
        )
        .expect("gdn_tree_verify Metal kernel source has no NUL byte")
    })
}

fn is_supported_float_dtype(dtype: Dtype) -> bool {
    matches!(dtype, Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16)
}

fn cast_if_needed(arr: &InlineArray, dtype: Dtype) -> InlineArray {
    if arr.dtype() == dtype {
        arr.clone()
    } else {
        arr.as_dtype(dtype)
    }
}

/// Validate topological parent indices before dispatching Metal tree kernels
/// so an out-of-bounds or cyclic `parents[t]` can never read past `tg_states`
/// or `qkv` on GPU.
///
/// Requires `parents.len() == n`, `parents[t] == -1` or `0 <= parents[t] < t`
/// (and `< n`).
fn validate_tree_parents(parents: &[i32], n: usize, op: &str) -> RuntimeResult<()> {
    if parents.len() != n {
        return Err(RuntimeError::Config(format!(
            "{op} parents length {} does not match node count {n}",
            parents.len()
        )));
    }
    for (t, &p) in parents.iter().enumerate() {
        if p == -1 {
            continue;
        }
        if p < 0 || (p as usize) >= t || (p as usize) >= n {
            return Err(RuntimeError::Config(format!(
                "{op} invalid parents[{t}]={p}: must be -1 or in 0..{t} (n={n})"
            )));
        }
    }
    Ok(())
}

/// Depthwise causal conv1d + SiLU over a topologically sorted candidate tree.
///
/// * `conv_state`: `[1, ck - 1, cd]` pre-tree convolution state
/// * `qkv`: `[1, n, cd]` projected conv inputs for the tree nodes
/// * `weight`: `[cd, ck, 1]` depthwise conv weights
/// * `parents`: `[n]` int32 topological parent indices (`parents[0] == -1`,
///   `0 <= parents[i] < i` for `i > 0`)
pub fn conv1d_tree_silu(
    conv_state: &InlineArray,
    qkv: &InlineArray,
    weight: &InlineArray,
    parents: &InlineArray,
) -> RuntimeResult<InlineArray> {
    if qkv.ndim() != 3 || weight.ndim() != 3 || conv_state.ndim() != 3 || parents.ndim() != 1 {
        return Err(RuntimeError::Config(format!(
            "conv1d_tree_silu invalid tensor ranks: conv_state={:?}, qkv={:?}, weight={:?}, parents={:?}",
            conv_state.shape(),
            qkv.shape(),
            weight.shape(),
            parents.shape(),
        )));
    }
    let b = qkv.dim(0);
    let n = qkv.dim(1);
    let cd = qkv.dim(2);
    let ck = weight.dim(1);
    if b != 1 || n <= 0 || cd <= 0 || ck <= 0 || parents.dim(0) != n || weight.dim(0) != cd {
        return Err(RuntimeError::Config(format!(
            "conv1d_tree_silu shape mismatch: b={b}, n={n}, cd={cd}, ck={ck}, parents={}, weight={:?}",
            parents.dim(0),
            weight.shape()
        )));
    }
    if conv_state.dim(0) != 1 || conv_state.dim(1) != ck - 1 || conv_state.dim(2) != cd {
        return Err(RuntimeError::Config(format!(
            "conv1d_tree_silu conv_state {:?} expected [1, {}, {}]",
            conv_state.shape(),
            ck - 1,
            cd
        )));
    }

    if parents.dtype() != Dtype::Int32 {
        return Err(RuntimeError::Config(format!(
            "conv1d_tree_silu parents must be int32, got {:?}",
            parents.dtype()
        )));
    }
    let parent_vals = parents.clone();
    validate_tree_parents(
        parent_vals.as_slice::<i32>(),
        n as usize,
        "conv1d_tree_silu",
    )?;

    let dtype = qkv.dtype();
    if ck == 1 {
        let w = cast_if_needed(weight, dtype).reshape(&[1, 1, cd]);
        return Ok(qkv.multiply(&w).fused_silu());
    }

    if is_supported_float_dtype(dtype)
        && !qkv.is_tracer()
        && !conv_state.is_tracer()
        && !weight.is_tracer()
    {
        let conv_state_t = cast_if_needed(conv_state, dtype);
        let weight_t = cast_if_needed(weight, dtype);
        // Use register-only `ConvAncestors` SIMD-shuffle chain when every
        // threadgroup consists solely of full 32-lane simdgroups (`cd % 32 == 0`)
        // and the tree fits inside one SIMD width (`n <= 32`).
        let use_simd_ancestors = i32::from(n <= 32 && ck > 1 && ck <= 8 && cd % 32 == 0);
        let tg_x = if use_simd_ancestors == 1 {
            (cd.min(256) / 32) * 32
        } else {
            cd.clamp(1, 256)
        };
        let out_shape = [1, n, cd];
        let mut outputs = conv1d_tree_silu_kernel().call(
            &[&conv_state_t, qkv, &weight_t, parents],
            &[(&out_shape[..], dtype)],
            [cd, n, 1],
            [tg_x, 1, 1],
            &[
                ("T", TemplateArg::Dtype(dtype)),
                ("CK", TemplateArg::Int(ck)),
                ("CD", TemplateArg::Int(cd)),
                ("SIMD_ANCESTORS", TemplateArg::Int(use_simd_ancestors)),
            ],
        )?;
        return Ok(outputs.pop().expect("conv1d_tree_silu returns one output"));
    }

    conv1d_tree_silu_fallback(conv_state, qkv, weight, parents, n, ck, cd, dtype)
}

#[allow(clippy::too_many_arguments)]
fn conv1d_tree_silu_fallback(
    conv_state: &InlineArray,
    qkv: &InlineArray,
    weight: &InlineArray,
    parents: &InlineArray,
    n: i32,
    ck: i32,
    cd: i32,
    dtype: Dtype,
) -> RuntimeResult<InlineArray> {
    let parents_eval = parents.clone();
    let parent_slice = parents_eval.as_slice::<i32>();
    let qkv_eval = cast_if_needed(qkv, Dtype::Float32);
    let state_eval = cast_if_needed(conv_state, Dtype::Float32);
    let weight_eval = cast_if_needed(weight, Dtype::Float32);

    let mut per_node = Vec::with_capacity(n as usize);
    for node in 0..n as usize {
        let mut window_slices: Vec<InlineArray> = Vec::with_capacity(ck as usize);
        let mut cur = node as i32;
        let mut past_root = 0i32;
        for _step in 0..ck {
            let slice = if cur >= 0 {
                let idx = cur;
                cur = parent_slice[cur as usize];
                qkv_eval.slice(&[0, idx, 0], &[1, idx + 1, cd])
            } else {
                let state_idx = (ck - 1) - 1 - past_root;
                past_root += 1;
                if state_idx >= 0 {
                    state_eval.slice(&[0, state_idx, 0], &[1, state_idx + 1, cd])
                } else {
                    InlineArray::zeros_f32(&[1, 1, cd])
                }
            };
            window_slices.push(slice);
        }
        window_slices.reverse();
        let refs: Vec<&InlineArray> = window_slices.iter().collect();
        let win = ops::concatenate_axis(&refs, 1); // [1, ck, cd]
        let out = win
            .conv1d(&weight_eval, 1, 0, 1, cd)
            .fused_silu()
            .as_dtype(dtype);
        per_node.push(out);
    }
    let refs: Vec<&InlineArray> = per_node.iter().collect();
    Ok(ops::concatenate_axis(&refs, 1))
}

/// Evaluate the Gated Delta Network recurrence across every root-to-node path
/// of a topological candidate tree in a single Metal dispatch without mutating
/// the pre-tree recurrent state.
///
/// * `q`, `k`: `[1, N, Hk, Dk]`
/// * `v`: `[1, N, Hv, Dv]`
/// * `g`: `[1, N, Hv]`
/// * `beta`: `[1, N, Hv]`
/// * `state_in`: `[1, Hv, Dv, Dk]`
/// * `parents`: `[N]` int32 (`parents[0] == -1`, `0 <= parents[i] < i`)
pub fn gdn_tree_verify(
    q: &InlineArray,
    k: &InlineArray,
    v: &InlineArray,
    g: &InlineArray,
    beta: &InlineArray,
    state_in: &InlineArray,
    parents: &InlineArray,
) -> RuntimeResult<InlineArray> {
    gdn_tree_verify_with_alive(q, k, v, g, beta, state_in, parents, None)
}

/// [`gdn_tree_verify`] with an optional `[N]` int32 subtree-pruning `alive`
/// mask (`0` = pruned by grammar bitmask; skips recurrence work and writes `0`
/// for pruned nodes; callers must ensure every alive node's ancestors are also
/// alive).
#[allow(clippy::too_many_arguments)]
pub fn gdn_tree_verify_with_alive(
    q: &InlineArray,
    k: &InlineArray,
    v: &InlineArray,
    g: &InlineArray,
    beta: &InlineArray,
    state_in: &InlineArray,
    parents: &InlineArray,
    alive: Option<&InlineArray>,
) -> RuntimeResult<InlineArray> {
    if q.ndim() != 4
        || k.ndim() != 4
        || v.ndim() != 4
        || g.ndim() != 3
        || beta.ndim() != 3
        || state_in.ndim() != 4
        || parents.ndim() != 1
    {
        return Err(RuntimeError::Config(format!(
            "gdn_tree_verify invalid ranks: q={:?}, k={:?}, v={:?}, g={:?}, beta={:?}, state={:?}, parents={:?}",
            q.shape(),
            k.shape(),
            v.shape(),
            g.shape(),
            beta.shape(),
            state_in.shape(),
            parents.shape(),
        )));
    }
    let b = q.dim(0);
    let n = q.dim(1);
    let hk = q.dim(2);
    let dk = q.dim(3);
    let hv = v.dim(2);
    let dv = v.dim(3);
    if b != 1 || n <= 0 || hk <= 0 || hv <= 0 || dk <= 0 || dv <= 0 || (hv % hk) != 0 {
        return Err(RuntimeError::Config(format!(
            "gdn_tree_verify invalid geometry: b={b}, n={n}, hk={hk}, hv={hv}, dk={dk}, dv={dv}"
        )));
    }

    if parents.ndim() != 1 || parents.dim(0) != n || parents.dtype() != Dtype::Int32 {
        return Err(RuntimeError::Config(format!(
            "gdn_tree_verify parents must be [{} ] int32, got {:?} {:?}",
            n,
            parents.shape(),
            parents.dtype()
        )));
    }
    let parent_vals = parents.clone();
    let parent_slice = parent_vals.as_slice::<i32>();
    validate_tree_parents(parent_slice, n as usize, "gdn_tree_verify")?;

    if let Some(mask) = alive {
        if mask.ndim() != 1 || mask.dim(0) != n || mask.dtype() != Dtype::Int32 {
            return Err(RuntimeError::Config(format!(
                "gdn_tree_verify alive mask must be [{n}] int32, got {:?} {:?}",
                mask.shape(),
                mask.dtype()
            )));
        }
        let mask_vals = mask.clone();
        let mask_slice = mask_vals.as_slice::<i32>();
        for (t, (&a, &p)) in mask_slice.iter().zip(parent_slice.iter()).enumerate() {
            if a != 0 && p >= 0 && mask_slice[p as usize] == 0 {
                return Err(RuntimeError::Config(format!(
                    "gdn_tree_verify alive[{t}] != 0 while ancestor parents[{t}]={p} is pruned"
                )));
            }
        }
    }

    let in_dtype = q.dtype();
    let st_dtype = state_in.dtype();
    let tg_sram_bytes = (n as usize)
        .checked_mul(dk as usize)
        .and_then(|elems| elems.checked_mul(std::mem::size_of::<f32>()))
        .unwrap_or(usize::MAX);

    let can_use_metal = is_supported_float_dtype(in_dtype)
        && is_supported_float_dtype(st_dtype)
        && dk % 32 == 0
        && dk <= 256
        && tg_sram_bytes <= MAX_TG_SRAM_BYTES
        && !q.is_tracer()
        && !k.is_tracer()
        && !v.is_tracer()
        && !g.is_tracer()
        && !beta.is_tracer()
        && !state_in.is_tracer();

    if can_use_metal {
        let k_t = cast_if_needed(k, in_dtype);
        let v_t = cast_if_needed(v, in_dtype);
        let beta_t = cast_if_needed(beta, in_dtype);
        let g_f32 = cast_if_needed(g, Dtype::Float32);
        let out_shape = [1, n, hv, dv];
        let max_n = (MAX_TG_SRAM_BYTES / ((dk as usize) * std::mem::size_of::<f32>())) as i32;
        // Bucket threadgroup SRAM capacity to powers of two and pass actual `n`
        // via runtime `params`, cutting Metal shader JIT compilations from O(N) to O(log N).
        let n_cap = (n as usize).next_power_of_two().min(max_n as usize) as i32;
        let params = InlineArray::from_i32_slice_shaped(&[n], &[1]);
        let dummy_alive;
        let (alive_arg, use_alive) = match alive {
            Some(mask) => (mask, 1),
            None => {
                dummy_alive = InlineArray::from_i32_slice_shaped(&[1], &[1]);
                (&dummy_alive, 0)
            }
        };
        let mut outputs = gdn_tree_verify_kernel().call(
            &[
                q, &k_t, &v_t, &g_f32, &beta_t, state_in, parents, &params, alive_arg,
            ],
            &[(&out_shape[..], in_dtype)],
            [32, dv, hv],
            [32, 1, 1],
            &[
                ("InT", TemplateArg::Dtype(in_dtype)),
                ("StT", TemplateArg::Dtype(st_dtype)),
                ("Hk", TemplateArg::Int(hk)),
                ("Hv", TemplateArg::Int(hv)),
                ("Dk", TemplateArg::Int(dk)),
                ("Dv", TemplateArg::Int(dv)),
                ("N_CAP", TemplateArg::Int(n_cap)),
                ("USE_ALIVE", TemplateArg::Int(use_alive)),
            ],
        )?;
        return Ok(outputs.pop().expect("gdn_tree_verify returns one output"));
    }

    gdn_tree_verify_fallback(
        q, k, v, g, beta, state_in, parents, alive, n, hk, hv, dk, dv,
    )
}

#[allow(clippy::too_many_arguments)]
fn gdn_tree_verify_fallback(
    q: &InlineArray,
    k: &InlineArray,
    v: &InlineArray,
    g: &InlineArray,
    beta: &InlineArray,
    state_in: &InlineArray,
    parents: &InlineArray,
    alive: Option<&InlineArray>,
    n: i32,
    hk: i32,
    hv: i32,
    dk: i32,
    dv: i32,
) -> RuntimeResult<InlineArray> {
    let parents_eval = parents.clone();
    let parent_slice = parents_eval.as_slice::<i32>();
    let alive_eval = alive.cloned();
    let alive_slice = alive_eval.as_ref().map(|a| a.as_slice::<i32>());
    let mut node_states: Vec<Option<InlineArray>> = Vec::with_capacity(n as usize);
    let mut outputs: Vec<InlineArray> = Vec::with_capacity(n as usize);

    for (t, &p) in parent_slice.iter().enumerate().take(n as usize) {
        if alive_slice.is_some_and(|m| m[t] == 0) {
            node_states.push(None);
            outputs.push(InlineArray::zeros(&[1, 1, hv, dv], q.dtype_raw()));
            continue;
        }
        let prev_state = if p < 0 {
            state_in
        } else {
            node_states[p as usize]
                .as_ref()
                .expect("validated alive ancestor state")
        };
        let ti = t as i32;
        let qt = q.slice(&[0, ti, 0, 0], &[1, ti + 1, hk, dk]);
        let kt = k.slice(&[0, ti, 0, 0], &[1, ti + 1, hk, dk]);
        let vt = v.slice(&[0, ti, 0, 0], &[1, ti + 1, hv, dv]);
        let gt = g.slice(&[0, ti, 0], &[1, ti + 1, hv]);
        let bt = beta.slice(&[0, ti, 0], &[1, ti + 1, hv]);
        let (y_t, next_state) = InlineArray::gdn_metal_step(&qt, &kt, &vt, &gt, &bt, prev_state, 1);
        node_states.push(Some(next_state));
        outputs.push(y_t);
    }

    let refs: Vec<&InlineArray> = outputs.iter().collect();
    Ok(ops::concatenate_axis(&refs, 1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compat::random;

    fn collect_path(parents: &[i32], mut node: usize) -> Vec<usize> {
        let mut path = Vec::new();
        loop {
            path.push(node);
            let p = parents[node];
            if p < 0 {
                break;
            }
            node = p as usize;
        }
        path.reverse();
        path
    }

    fn max_abs_diff(a: &InlineArray, b: &InlineArray) -> f32 {
        let diff = a
            .as_dtype(Dtype::Float32)
            .subtract(&b.as_dtype(Dtype::Float32))
            .abs()
            .max(None);
        diff.eval();
        diff.item_f32()
    }

    #[test]
    fn conv1d_tree_silu_matches_straight_path_per_node() {
        // 12-node branching tree up to depth 4:
        //         0
        //       / | \
        //      1  2  3
        //     /\  |   \
        //    4  5 6    7
        //   /   |     / \
        //  8    9    10 11
        let parents = [-1i32, 0, 0, 0, 1, 1, 2, 3, 4, 5, 7, 7];
        let n = parents.len() as i32;
        let ck = 4i32;
        let cd = 96i32;

        random::seed(101);
        for &(dtype, tol) in &[(Dtype::Float32, 1e-5f32), (Dtype::Bfloat16, 4e-2f32)] {
            let conv_state = random::normal(&[1, ck - 1, cd], dtype);
            let qkv = random::normal(&[1, n, cd], dtype);
            let weight = random::normal(&[cd, ck, 1], dtype);
            let parents_arr = InlineArray::from_i32_slice(&parents);

            let tree_out =
                conv1d_tree_silu(&conv_state, &qkv, &weight, &parents_arr).expect("conv tree");
            tree_out.eval();

            for node in 0..parents.len() {
                let path = collect_path(&parents, node);
                let idx = InlineArray::from_i32_slice(
                    &path.iter().map(|&i| i as i32).collect::<Vec<_>>(),
                );
                let path_qkv = qkv.take_axis(&idx, 1);
                let conv_in = conv_state.concatenate_2(&path_qkv, 1);
                let straight_out = conv_in.conv1d(&weight, 1, 0, 1, cd).fused_silu();
                let last = straight_out.dim(1);
                let want = straight_out.slice(&[0, last - 1, 0], &[1, last, cd]);
                let got = tree_out.slice(&[0, node as i32, 0], &[1, node as i32 + 1, cd]);
                let diff = max_abs_diff(&got, &want);
                assert!(
                    diff <= tol,
                    "dtype={dtype:?} node={node}: conv1d_tree_silu max_abs_diff={diff} > {tol}"
                );
            }
        }
    }

    #[test]
    fn gdn_tree_verify_matches_straight_path_per_node() {
        // 16-node branching tree up to depth 5.
        let parents = [-1i32, 0, 0, 1, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11];
        let n = parents.len() as i32;
        let hk = 2i32;
        let hv = 4i32;
        let dv = 32i32;

        for &dk in &[64i32, 128i32] {
            for &(dtype, tol) in &[(Dtype::Float32, 1e-5f32), (Dtype::Bfloat16, 1e-2f32)] {
                random::seed(202 + dk as u64);
                let q = random::normal(&[1, n, hk, dk], dtype);
                let k = random::normal(&[1, n, hk, dk], dtype)
                    .multiply(&InlineArray::from_f32(1.0 / (dk as f32).sqrt()))
                    .as_dtype(dtype);
                let v = random::normal(&[1, n, hv, dv], dtype);
                let g = random::uniform_range(0.5f32, 0.99f32, &[1, n, hv], Dtype::Float32);
                let beta = random::uniform_range(0.05f32, 0.9f32, &[1, n, hv], dtype);
                let state_in = random::normal(&[1, hv, dv, dk], Dtype::Float32);
                let parents_arr = InlineArray::from_i32_slice(&parents);

                let tree_y = gdn_tree_verify(&q, &k, &v, &g, &beta, &state_in, &parents_arr)
                    .expect("gdn tree verify");
                tree_y.eval();

                for node in 0..parents.len() {
                    let path = collect_path(&parents, node);
                    let len = path.len() as i32;
                    let idx = InlineArray::from_i32_slice(
                        &path.iter().map(|&i| i as i32).collect::<Vec<_>>(),
                    );
                    let pq = q.take_axis(&idx, 1);
                    let pk = k.take_axis(&idx, 1);
                    let pv = v.take_axis(&idx, 1);
                    let pg = g.take_axis(&idx, 1);
                    let pbeta = beta.take_axis(&idx, 1);
                    let (straight_y, _) =
                        InlineArray::gdn_metal_step(&pq, &pk, &pv, &pg, &pbeta, &state_in, len);
                    let want = straight_y.slice(&[0, len - 1, 0, 0], &[1, len, hv, dv]);
                    let got = tree_y.slice(&[0, node as i32, 0, 0], &[1, node as i32 + 1, hv, dv]);
                    let diff = max_abs_diff(&got, &want);
                    assert!(
                        diff <= tol,
                        "dk={dk} dtype={dtype:?} node={node}: gdn_tree_verify max_abs_diff={diff} > {tol}"
                    );
                }
            }
        }
    }

    #[test]
    fn tree_kernels_reject_invalid_parents_before_dispatch() {
        let n = 4i32;
        let ck = 4i32;
        let cd = 16i32;
        let conv_state = InlineArray::zeros_f32(&[1, ck - 1, cd]);
        let qkv = InlineArray::zeros_f32(&[1, n, cd]);
        let weight = InlineArray::zeros_f32(&[cd, ck, 1]);

        let hk = 1i32;
        let hv = 1i32;
        let dk = 32i32;
        let dv = 32i32;
        let q = InlineArray::zeros_f32(&[1, n, hk, dk]);
        let k = InlineArray::zeros_f32(&[1, n, hk, dk]);
        let v = InlineArray::zeros_f32(&[1, n, hv, dv]);
        let g = InlineArray::zeros_f32(&[1, n, hv]);
        let beta = InlineArray::zeros_f32(&[1, n, hv]);
        let state = InlineArray::zeros_f32(&[1, hv, dv, dk]);

        for bad in &[
            [-1i32, 0, 2, 1], // forward ref p == t
            [-1, 0, 5, 1],    // out of bounds p >= N
            [-1, -2, 0, 1],   // negative != -1
        ] {
            let parents = InlineArray::from_i32_slice(bad);
            assert!(
                conv1d_tree_silu(&conv_state, &qkv, &weight, &parents).is_err(),
                "conv1d_tree_silu should reject {bad:?}"
            );
            assert!(
                gdn_tree_verify(&q, &k, &v, &g, &beta, &state, &parents).is_err(),
                "gdn_tree_verify should reject {bad:?}"
            );
        }
    }

    #[test]
    fn conv1d_tree_silu_fallback_large_tree_and_unaligned_cd() {
        // Exercises the non-SIMD_ANCESTORS path (`n > 32` and `cd % 32 != 0`).
        for &(n, cd) in &[(36i32, 64i32), (8i32, 24i32)] {
            let parents: Vec<i32> = (0..n).map(|i| if i == 0 { -1 } else { i / 2 }).collect();
            let ck = 4i32;
            random::seed(303 + n as u64 + cd as u64);
            let conv_state = random::normal(&[1, ck - 1, cd], Dtype::Float32);
            let qkv = random::normal(&[1, n, cd], Dtype::Float32);
            let weight = random::normal(&[cd, ck, 1], Dtype::Float32);
            let parents_arr = InlineArray::from_i32_slice(&parents);
            let out = conv1d_tree_silu(&conv_state, &qkv, &weight, &parents_arr).unwrap();
            out.eval();

            for node in [0usize, 1, (n / 2) as usize, (n - 1) as usize] {
                let path = collect_path(&parents, node);
                let idx = InlineArray::from_i32_slice(
                    &path.iter().map(|&i| i as i32).collect::<Vec<_>>(),
                );
                let conv_in = conv_state.concatenate_2(&qkv.take_axis(&idx, 1), 1);
                let straight = conv_in.conv1d(&weight, 1, 0, 1, cd).fused_silu();
                let last = straight.dim(1);
                let want = straight.slice(&[0, last - 1, 0], &[1, last, cd]);
                let got = out.slice(&[0, node as i32, 0], &[1, node as i32 + 1, cd]);
                assert!(max_abs_diff(&got, &want) <= 1e-5);
            }
        }
    }

    #[test]
    fn gdn_tree_verify_with_alive_skips_pruned_and_matches_alive_nodes() {
        let parents = [-1i32, 0, 0, 1, 2, 2, 3, 5];
        let alive = [1i32, 1, 0, 1, 0, 0, 1, 0];
        let n = parents.len() as i32;
        random::seed(404);
        let q = random::normal(&[1, n, 2, 64], Dtype::Float32);
        let k = random::normal(&[1, n, 2, 64], Dtype::Float32);
        let v = random::normal(&[1, n, 4, 32], Dtype::Float32);
        let g = random::uniform_range(0.5f32, 0.99f32, &[1, n, 4], Dtype::Float32);
        let beta = random::uniform_range(0.05f32, 0.9f32, &[1, n, 4], Dtype::Float32);
        let state = random::normal(&[1, 4, 32, 64], Dtype::Float32);
        let parents_arr = InlineArray::from_i32_slice(&parents);
        let alive_arr = InlineArray::from_i32_slice(&alive);

        let unpruned = gdn_tree_verify(&q, &k, &v, &g, &beta, &state, &parents_arr).unwrap();
        let pruned = gdn_tree_verify_with_alive(
            &q,
            &k,
            &v,
            &g,
            &beta,
            &state,
            &parents_arr,
            Some(&alive_arr),
        )
        .unwrap();
        unpruned.eval();
        pruned.eval();

        for (t, &is_alive) in alive.iter().enumerate() {
            let got = pruned.slice(&[0, t as i32, 0, 0], &[1, t as i32 + 1, 4, 32]);
            if is_alive != 0 {
                let want = unpruned.slice(&[0, t as i32, 0, 0], &[1, t as i32 + 1, 4, 32]);
                assert_eq!(max_abs_diff(&got, &want), 0.0, "alive node {t} drifted");
            } else {
                let zero = InlineArray::zeros(&[1, 1, 4, 32], Dtype::Float32);
                assert_eq!(max_abs_diff(&got, &zero), 0.0, "pruned node {t} not zeroed");
            }
        }

        // Alive child under pruned parent must be rejected.
        let bad_alive = InlineArray::from_i32_slice(&[1, 1, 0, 1, 1, 0, 1, 0]);
        assert!(
            gdn_tree_verify_with_alive(
                &q,
                &k,
                &v,
                &g,
                &beta,
                &state,
                &parents_arr,
                Some(&bad_alive)
            )
            .is_err()
        );
    }
}
