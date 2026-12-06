//! Fused Metal 3.1 kernels for QSA (Query-Sparse Attention):
//!
//! 1. [`qsa_radix_select`] — exact per-query 4-bit radix-histogram top-k block
//!    selection (`O(N)` single-TG scan over order-preserving uint32 keys,
//!    deterministic ascending index output without sorting).
//! 2. [`qsa_sparse_sdpa`] — fused block-sparse gathered FlashAttention over
//!    only the selected key blocks using online softmax in fp32 (eliminates
//!    the `O(L * S)` dense mask allocation and masked full-sequence SDPA).

use crate::InlineArray;
use crate::compat::Dtype;
use crate::error::{RuntimeError, RuntimeResult};
use crate::{MetalKernel, TemplateArg};
use std::sync::OnceLock;

const RADIX_HEADER: &str = r#"
#pragma METAL fp contract(off)

inline uint qsa_float_to_order_key(float val) {
    if (isnan(val)) {
        return 0u;
    }
    if (val == 0.0f) {
        val = 0.0f;
    }
    uint raw = as_type<uint>(val);
    return ((raw & 0x80000000u) != 0u) ? ~raw : (raw | 0x80000000u);
}
"#;

const SDPA_HEADER: &str = r#"
#pragma METAL fp contract(off)
"#;

const RADIX_SELECT_SOURCE: &str = r#"
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    uint N = uint(scores_shape[1]);
    uint K = uint(params[0]);
    if (row >= uint(scores_shape[0]) || N == 0u || K == 0u) {
        return;
    }
    ulong row_off = ulong(row) * ulong(N);

    threadgroup uint partial[8][16];
    threadgroup uint hist[16];
    threadgroup uint sg_totals[8];
    threadgroup uint prefix;
    threadgroup uint remaining;
    threadgroup uint gt_written;
    threadgroup uint eq_written;

    if (tid == 0u) {
        prefix = 0u;
        remaining = K;
        gt_written = 0u;
        eq_written = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int pass = 0; pass < 8; ++pass) {
        uint shift = uint((7 - pass) * 4);
        uint cur_prefix = prefix;
        uint prefix_mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (shift + 4u));

        uint local_bins[16] = {
            0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
            0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u
        };
        for (uint i = tid; i < N; i += 256u) {
            uint key = qsa_float_to_order_key(scores[row_off + ulong(i)]);
            if (pass == 0 || ((key & prefix_mask) == cur_prefix)) {
                local_bins[(key >> shift) & 0xFu] += 1u;
            }
        }
        for (uint b = 0u; b < 16u; ++b) {
            uint sg_count = simd_sum(local_bins[b]);
            if (lane == 0u) {
                partial[sg][b] = sg_count;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 16u) {
            uint total = 0u;
            for (uint s = 0u; s < 8u; ++s) {
                total += partial[s][tid];
            }
            hist[tid] = total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint rem = remaining;
            for (int b = 15; b >= 0; --b) {
                uint c = hist[b];
                if (rem <= c) {
                    prefix = cur_prefix | (uint(b) << shift);
                    remaining = rem;
                    break;
                }
                rem -= c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint threshold = prefix;
    ulong out_row_off = ulong(row) * ulong(K);

    // Emit pass 1: all keys strictly greater than `threshold`, in index order.
    for (uint base = 0u; base < N; base += 256u) {
        uint idx = base + tid;
        uint is_match = 0u;
        if (idx < N) {
            uint key = qsa_float_to_order_key(scores[row_off + ulong(idx)]);
            is_match = (key > threshold) ? 1u : 0u;
        }
        uint lane_off = simd_prefix_exclusive_sum(is_match);
        uint sg_sum = simd_sum(is_match);
        if (lane == 0u) {
            sg_totals[sg] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_base = 0u;
        for (uint s = 0u; s < sg; ++s) {
            sg_base += sg_totals[s];
        }
        uint write_idx = gt_written + sg_base + lane_off;
        if (is_match != 0u && write_idx < K) {
            indices[out_row_off + ulong(write_idx)] = int(idx);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint chunk_total = 0u;
            for (uint s = 0u; s < 8u; ++s) {
                chunk_total += sg_totals[s];
            }
            gt_written += chunk_total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Emit pass 2: tie-breaking on `key == threshold` until `K` slots filled.
    for (uint base = 0u; base < N; base += 256u) {
        if (gt_written + eq_written >= K) {
            break;
        }
        uint idx = base + tid;
        uint is_match = 0u;
        if (idx < N) {
            uint key = qsa_float_to_order_key(scores[row_off + ulong(idx)]);
            is_match = (key == threshold) ? 1u : 0u;
        }
        uint lane_off = simd_prefix_exclusive_sum(is_match);
        uint sg_sum = simd_sum(is_match);
        if (lane == 0u) {
            sg_totals[sg] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_base = 0u;
        for (uint s = 0u; s < sg; ++s) {
            sg_base += sg_totals[s];
        }
        uint write_idx = gt_written + eq_written + sg_base + lane_off;
        if (is_match != 0u && write_idx < K) {
            indices[out_row_off + ulong(write_idx)] = int(idx);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint chunk_total = 0u;
            for (uint s = 0u; s < 8u; ++s) {
                chunk_total += sg_totals[s];
            }
            eq_written += chunk_total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"#;

const SPARSE_SDPA_SOURCE: &str = r#"
    constexpr int ELEMS = (D + 31) / 32;
    uint lane = thread_position_in_threadgroup.x;
    uint q_idx = threadgroup_position_in_grid.x;
    uint hq = threadgroup_position_in_grid.y;
    uint b = threadgroup_position_in_grid.z;
    uint B = uint(q_shape[0]);
    uint Hq = uint(q_shape[1]);
    uint Q = uint(q_shape[2]);
    uint Hkv = uint(k_shape[1]);
    int S = k_shape[2];
    uint Hb = uint(block_indices_shape[1]);
    int TopK = block_indices_shape[3];
    if (q_idx >= Q || hq >= Hq || b >= B) {
        return;
    }

    int BlockSize = params[0];
    int QueryOffset = params[1];
    int IsCausal = params[2];

    uint hkv = hq / (Hq / Hkv);
    uint hb = (Hb == 1u) ? 0u : hq;

    int64_t q_row_base = int64_t(b) * q_strides[0]
        + int64_t(hq) * q_strides[1]
        + int64_t(q_idx) * q_strides[2];
    int64_t q_d_stride = q_strides[3];
    int64_t k_head_base = int64_t(b) * k_strides[0] + int64_t(hkv) * k_strides[1];
    int64_t k_t_stride = k_strides[2];
    int64_t k_d_stride = k_strides[3];
    int64_t v_head_base = int64_t(b) * v_strides[0] + int64_t(hkv) * v_strides[1];
    int64_t v_t_stride = v_strides[2];
    int64_t v_d_stride = v_strides[3];
    int64_t ind_row_base = int64_t(b) * block_indices_strides[0]
        + int64_t(hb) * block_indices_strides[1]
        + int64_t(q_idx) * block_indices_strides[2];
    int64_t ind_k_stride = block_indices_strides[3];

    float attn_scale = scale[0];
    float q_reg[ELEMS];
    float acc_reg[ELEMS];
    for (int e = 0; e < ELEMS; ++e) {
        int d = int(lane) + e * 32;
        q_reg[e] = (d < D) ? static_cast<float>(q[q_row_base + int64_t(d) * q_d_stride]) : 0.0f;
        acc_reg[e] = 0.0f;
    }

    float m = -INFINITY;
    float l = 0.0f;
    int causal_lim = (IsCausal != 0) ? min(S, QueryOffset + int(q_idx) + 1) : S;

    for (int ki = 0; ki < TopK; ++ki) {
        int blk = block_indices[ind_row_base + int64_t(ki) * ind_k_stride];
        if (blk < 0) {
            continue;
        }
        int t_start = blk * BlockSize;
        if (t_start >= causal_lim) {
            continue;
        }
        int t_end = min(t_start + BlockSize, causal_lim);
        for (int t = t_start; t < t_end; ++t) {
            int64_t k_row = k_head_base + int64_t(t) * k_t_stride;
            int64_t v_row = v_head_base + int64_t(t) * v_t_stride;
            float dot = 0.0f;
            for (int e = 0; e < ELEMS; ++e) {
                int d = int(lane) + e * 32;
                if (d < D) {
                    dot += q_reg[e] * static_cast<float>(k[k_row + int64_t(d) * k_d_stride]);
                }
            }
            dot = simd_sum(dot) * attn_scale;

            float m_new = max(m, dot);
            float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
            float p = (dot == -INFINITY || m_new == -INFINITY) ? 0.0f : exp(dot - m_new);
            l = l * alpha + p;
            for (int e = 0; e < ELEMS; ++e) {
                int d = int(lane) + e * 32;
                float vv = (d < D) ? static_cast<float>(v[v_row + int64_t(d) * v_d_stride]) : 0.0f;
                acc_reg[e] = acc_reg[e] * alpha + p * vv;
            }
            m = m_new;
        }
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    ulong out_row_base = ((ulong(b) * ulong(Hq) + ulong(hq)) * ulong(Q) + ulong(q_idx)) * ulong(D);
    for (int e = 0; e < ELEMS; ++e) {
        int d = int(lane) + e * 32;
        if (d < D) {
            out[out_row_base + ulong(d)] = static_cast<T>(acc_reg[e] * inv_l);
        }
    }
"#;

const PAGED_SPARSE_SDPA_SOURCE: &str = r#"
    constexpr int ELEMS = (D + 31) / 32;
    uint lane = thread_position_in_threadgroup.x;
    uint q_idx = threadgroup_position_in_grid.x;
    uint hq = threadgroup_position_in_grid.y;
    uint b = threadgroup_position_in_grid.z;
    uint B = uint(q_shape[0]);
    uint Hq = uint(q_shape[1]);
    uint Q = uint(q_shape[2]);
    int NumPages = k_pages_shape[0];
    uint Hkv = uint(k_pages_shape[1]);
    uint Hb = uint(physical_slots_shape[1]);
    int TopK = physical_slots_shape[3];
    if (q_idx >= Q || hq >= Hq || b >= B) {
        return;
    }

    int BlockSize = params[0];
    int QueryOffset = params[1];
    int TotalSeqLen = params[2];
    int IsCausal = params[3];

    uint hkv = hq / (Hq / Hkv);
    uint hb = (Hb == 1u) ? 0u : hq;

    int64_t q_row_base = int64_t(b) * q_strides[0]
        + int64_t(hq) * q_strides[1]
        + int64_t(q_idx) * q_strides[2];
    int64_t q_d_stride = q_strides[3];
    int64_t kp_page_stride = k_pages_strides[0];
    int64_t kp_head_base = int64_t(hkv) * k_pages_strides[1];
    int64_t kp_t_stride = k_pages_strides[2];
    int64_t kp_d_stride = k_pages_strides[3];
    int64_t vp_page_stride = v_pages_strides[0];
    int64_t vp_head_base = int64_t(hkv) * v_pages_strides[1];
    int64_t vp_t_stride = v_pages_strides[2];
    int64_t vp_d_stride = v_pages_strides[3];
    int64_t phys_row_base = int64_t(b) * physical_slots_strides[0]
        + int64_t(hb) * physical_slots_strides[1]
        + int64_t(q_idx) * physical_slots_strides[2];
    int64_t phys_k_stride = physical_slots_strides[3];
    int64_t log_row_base = int64_t(b) * logical_blocks_strides[0]
        + int64_t(hb) * logical_blocks_strides[1]
        + int64_t(q_idx) * logical_blocks_strides[2];
    int64_t log_k_stride = logical_blocks_strides[3];

    float attn_scale = scale[0];
    float q_reg[ELEMS];
    float acc_reg[ELEMS];
    for (int e = 0; e < ELEMS; ++e) {
        int d = int(lane) + e * 32;
        q_reg[e] = (d < D) ? static_cast<float>(q[q_row_base + int64_t(d) * q_d_stride]) : 0.0f;
        acc_reg[e] = 0.0f;
    }

    float m = -INFINITY;
    float l = 0.0f;
    int causal_lim = (IsCausal != 0) ? min(TotalSeqLen, QueryOffset + int(q_idx) + 1) : TotalSeqLen;

    for (int ki = 0; ki < TopK; ++ki) {
        int slot = physical_slots[phys_row_base + int64_t(ki) * phys_k_stride];
        int blk = logical_blocks[log_row_base + int64_t(ki) * log_k_stride];
        if (slot < 0 || slot >= NumPages || blk < 0) {
            continue;
        }
        int t_start = blk * BlockSize;
        if (t_start >= causal_lim) {
            continue;
        }
        int valid_len = min(BlockSize, causal_lim - t_start);
        int64_t k_page_base = int64_t(slot) * kp_page_stride + kp_head_base;
        int64_t v_page_base = int64_t(slot) * vp_page_stride + vp_head_base;
        for (int dt = 0; dt < valid_len; ++dt) {
            int64_t k_row = k_page_base + int64_t(dt) * kp_t_stride;
            int64_t v_row = v_page_base + int64_t(dt) * vp_t_stride;
            float dot = 0.0f;
            for (int e = 0; e < ELEMS; ++e) {
                int d = int(lane) + e * 32;
                if (d < D) {
                    dot += q_reg[e] * static_cast<float>(k_pages[k_row + int64_t(d) * kp_d_stride]);
                }
            }
            dot = simd_sum(dot) * attn_scale;

            float m_new = max(m, dot);
            float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
            float p = (dot == -INFINITY || m_new == -INFINITY) ? 0.0f : exp(dot - m_new);
            l = l * alpha + p;
            for (int e = 0; e < ELEMS; ++e) {
                int d = int(lane) + e * 32;
                float vv = (d < D) ? static_cast<float>(v_pages[v_row + int64_t(d) * vp_d_stride]) : 0.0f;
                acc_reg[e] = acc_reg[e] * alpha + p * vv;
            }
            m = m_new;
        }
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    ulong out_row_base = ((ulong(b) * ulong(Hq) + ulong(hq)) * ulong(Q) + ulong(q_idx)) * ulong(D);
    for (int e = 0; e < ELEMS; ++e) {
        int d = int(lane) + e * 32;
        if (d < D) {
            out[out_row_base + ulong(d)] = static_cast<T>(acc_reg[e] * inv_l);
        }
    }
"#;

fn radix_select_kernel() -> &'static MetalKernel {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::new(
            "pmetal_qsa_radix_select",
            &["scores", "params"],
            &["indices"],
            RADIX_SELECT_SOURCE,
            RADIX_HEADER,
        )
        .expect("pmetal_qsa_radix_select kernel source has no NUL byte")
    })
}

fn sparse_sdpa_kernel() -> &'static MetalKernel {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::new(
            "pmetal_qsa_sparse_sdpa",
            &["q", "k", "v", "block_indices", "scale", "params"],
            &["out"],
            SPARSE_SDPA_SOURCE,
            SDPA_HEADER,
        )
        .expect("pmetal_qsa_sparse_sdpa kernel source has no NUL byte")
        .allow_strided_inputs()
    })
}

fn paged_sparse_sdpa_kernel() -> &'static MetalKernel {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::new(
            "pmetal_qsa_paged_sparse_sdpa",
            &[
                "q",
                "k_pages",
                "v_pages",
                "physical_slots",
                "logical_blocks",
                "scale",
                "params",
            ],
            &["out"],
            PAGED_SPARSE_SDPA_SOURCE,
            SDPA_HEADER,
        )
        .expect("pmetal_qsa_paged_sparse_sdpa kernel source has no NUL byte")
        .allow_strided_inputs()
    })
}

/// Select the top `top_k` block indices along the last axis of `scores`
/// using an exact 8-pass 4-bit radix histogram on GPU.
///
/// Supports any tensor with `ndim >= 1` (`[..., N]`) and returns `[..., K]`
/// of dtype [`Dtype::Int32`].
pub fn qsa_radix_select(scores: &InlineArray, top_k: i32) -> RuntimeResult<InlineArray> {
    if scores.ndim() < 1 {
        return Err(RuntimeError::CxxException(
            "qsa_radix_select expects ndim >= 1".to_string(),
        ));
    }
    let n = scores.dim(-1);
    if top_k <= 0 || top_k > n {
        return Err(RuntimeError::CxxException(format!(
            "qsa_radix_select top_k ({top_k}) must be in 1..={n}"
        )));
    }
    let scores_f32 = if scores.dtype() == Dtype::Float32 {
        scores.clone()
    } else {
        scores.as_dtype(Dtype::Float32.as_i32())
    };
    let shape = scores_f32.shape().to_vec();
    let mut out_shape = shape.clone();
    *out_shape.last_mut().unwrap() = top_k;
    let n_rows_usize: usize = shape[..shape.len() - 1]
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(usize::try_from(d).ok()?))
        .ok_or_else(|| {
            RuntimeError::CxxException("qsa_radix_select row count overflow".to_string())
        })?;
    if n_rows_usize == 0 {
        return Ok(InlineArray::zeros(&out_shape, Dtype::Int32.as_i32()));
    }
    let n_rows = i32::try_from(n_rows_usize).map_err(|_| {
        RuntimeError::CxxException("qsa_radix_select row count exceeds i32::MAX".to_string())
    })?;
    let grid_x = n_rows.checked_mul(256).ok_or_else(|| {
        RuntimeError::CxxException("qsa_radix_select grid dimension overflow".to_string())
    })?;
    let flat = scores_f32.reshape(&[n_rows, n]);
    let params = InlineArray::from_i32_slice_shaped(&[top_k], &[1]);

    let mut outputs = radix_select_kernel().call(
        &[&flat, &params],
        &[(&[n_rows, top_k], Dtype::Int32)],
        [grid_x, 1, 1],
        [256, 1, 1],
        &[],
    )?;
    let out = outputs
        .pop()
        .ok_or_else(|| RuntimeError::CxxException("qsa_radix_select missing output".to_string()))?;
    Ok(out.reshape(&out_shape))
}

/// Block-sparse gathered SDPA over selected KV blocks.
///
/// * `q`: `[B, Hq, Q, D]`
/// * `k`, `v`: `[B, Hkv, S, D]`
/// * `block_indices`: `[B, Hb, Q, K]` i32 (`Hb == 1` broadcasts across heads or `Hb == Hq`)
#[allow(clippy::too_many_arguments)]
pub fn qsa_sparse_sdpa(
    q: &InlineArray,
    k: &InlineArray,
    v: &InlineArray,
    block_indices: &InlineArray,
    scale: f32,
    block_size: i32,
    query_offset: i32,
    is_causal: bool,
) -> RuntimeResult<InlineArray> {
    if q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4 || block_indices.ndim() != 4 {
        return Err(RuntimeError::CxxException(
            "qsa_sparse_sdpa expects 4D q, k, v, and block_indices".to_string(),
        ));
    }
    let b = q.dim(0);
    let hq = q.dim(1);
    let q_len = q.dim(2);
    let d = q.dim(3);
    let hkv = k.dim(1);
    let s = k.dim(2);
    let hb = block_indices.dim(1);
    let top_k = block_indices.dim(3);

    if !matches!(q.dtype(), Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16) {
        return Err(RuntimeError::CxxException(format!(
            "qsa_sparse_sdpa requires floating-point q, got {:?}",
            q.dtype()
        )));
    }
    if k.dim(0) != b || v.dim(0) != b || block_indices.dim(0) != b {
        return Err(RuntimeError::CxxException(
            "qsa_sparse_sdpa batch dimensions must match across q, k, v, and block_indices"
                .to_string(),
        ));
    }
    if v.dim(1) != hkv || k.dim(2) != v.dim(2) || k.dim(3) != d || v.dim(3) != d {
        return Err(RuntimeError::CxxException(
            "qsa_sparse_sdpa k and v shapes must match".to_string(),
        ));
    }
    if block_indices.dim(2) != q_len {
        return Err(RuntimeError::CxxException(
            "qsa_sparse_sdpa block_indices query dim must match q".to_string(),
        ));
    }
    if d <= 0 {
        return Err(RuntimeError::CxxException(
            "qsa_sparse_sdpa requires D > 0".to_string(),
        ));
    }
    if hkv <= 0 || hq % hkv != 0 {
        return Err(RuntimeError::CxxException(format!(
            "qsa_sparse_sdpa requires Hq ({hq}) divisible by Hkv ({hkv})"
        )));
    }
    if hb != 1 && hb != hq {
        return Err(RuntimeError::CxxException(format!(
            "qsa_sparse_sdpa requires block_indices heads ({hb}) == 1 or Hq ({hq})"
        )));
    }
    if block_size <= 0 || top_k <= 0 {
        return Err(RuntimeError::CxxException(format!(
            "qsa_sparse_sdpa requires block_size ({block_size}) > 0 and top_k ({top_k}) > 0"
        )));
    }

    let out_dtype = q.dtype();
    if b == 0 || q_len == 0 || s == 0 {
        return Ok(InlineArray::zeros(&[b, hq, q_len, d], out_dtype.as_i32()));
    }
    let grid_x = q_len.checked_mul(32).ok_or_else(|| {
        RuntimeError::CxxException("qsa_sparse_sdpa grid dimension overflow".to_string())
    })?;
    let k = if k.dtype() == out_dtype {
        k.clone()
    } else {
        k.as_dtype(out_dtype.as_i32())
    };
    let v = if v.dtype() == out_dtype {
        v.clone()
    } else {
        v.as_dtype(out_dtype.as_i32())
    };
    let block_indices = if block_indices.dtype() == Dtype::Int32 {
        block_indices.clone()
    } else {
        block_indices.as_dtype(Dtype::Int32.as_i32())
    };
    let scale_arr = InlineArray::from_slice(&[scale], &[1]);
    let params =
        InlineArray::from_i32_slice_shaped(&[block_size, query_offset, i32::from(is_causal)], &[3]);

    let mut outputs = sparse_sdpa_kernel().call(
        &[q, &k, &v, &block_indices, &scale_arr, &params],
        &[(&[b, hq, q_len, d], out_dtype)],
        [grid_x, hq, b],
        [32, 1, 1],
        &[
            ("T", TemplateArg::Dtype(out_dtype)),
            ("D", TemplateArg::Int(d)),
        ],
    )?;
    outputs
        .pop()
        .ok_or_else(|| RuntimeError::CxxException("qsa_sparse_sdpa missing output".to_string()))
}

/// Paged block-sparse gathered SDPA over non-contiguous KV pages.
///
/// * `q`: `[B, Hq, Q, D]`
/// * `k_pages`, `v_pages`: `[NumPages, Hkv, BlockSize, D]`
/// * `physical_slots`: `[B, Hb, Q, TopK]` i32 page index (`< 0` skipped)
/// * `logical_blocks`: `[B, Hb, Q, TopK]` i32 logical block index (for causal masking)
#[allow(clippy::too_many_arguments)]
pub fn qsa_paged_sparse_sdpa(
    q: &InlineArray,
    k_pages: &InlineArray,
    v_pages: &InlineArray,
    physical_slots: &InlineArray,
    logical_blocks: &InlineArray,
    scale: f32,
    block_size: i32,
    query_offset: i32,
    total_seq_len: i32,
    is_causal: bool,
) -> RuntimeResult<InlineArray> {
    if q.ndim() != 4
        || k_pages.ndim() != 4
        || v_pages.ndim() != 4
        || physical_slots.ndim() != 4
        || logical_blocks.ndim() != 4
    {
        return Err(RuntimeError::CxxException(
            "qsa_paged_sparse_sdpa expects 4D q, k_pages, v_pages, physical_slots, and logical_blocks"
                .to_string(),
        ));
    }
    let b = q.dim(0);
    let hq = q.dim(1);
    let q_len = q.dim(2);
    let d = q.dim(3);
    let num_pages = k_pages.dim(0);
    let hkv = k_pages.dim(1);
    let page_block_size = k_pages.dim(2);
    let hb = physical_slots.dim(1);
    let top_k = physical_slots.dim(3);

    if !matches!(q.dtype(), Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16) {
        return Err(RuntimeError::CxxException(format!(
            "qsa_paged_sparse_sdpa requires floating-point q, got {:?}",
            q.dtype()
        )));
    }
    if v_pages.shape() != k_pages.shape() {
        return Err(RuntimeError::CxxException(
            "qsa_paged_sparse_sdpa k_pages and v_pages shapes must match".to_string(),
        ));
    }
    if page_block_size != block_size || k_pages.dim(3) != d {
        return Err(RuntimeError::CxxException(format!(
            "qsa_paged_sparse_sdpa page shape [{num_pages}, {hkv}, {page_block_size}, {}] does not match block_size={block_size}, D={d}",
            k_pages.dim(3)
        )));
    }
    if physical_slots.shape() != logical_blocks.shape() {
        return Err(RuntimeError::CxxException(
            "qsa_paged_sparse_sdpa physical_slots and logical_blocks shapes must match".to_string(),
        ));
    }
    if physical_slots.dim(0) != b || physical_slots.dim(2) != q_len {
        return Err(RuntimeError::CxxException(
            "qsa_paged_sparse_sdpa index batch/query dims must match q".to_string(),
        ));
    }
    if d <= 0 || block_size <= 0 || top_k <= 0 {
        return Err(RuntimeError::CxxException(format!(
            "qsa_paged_sparse_sdpa requires D ({d}) > 0, block_size ({block_size}) > 0, top_k ({top_k}) > 0"
        )));
    }
    if hkv <= 0 || hq % hkv != 0 {
        return Err(RuntimeError::CxxException(format!(
            "qsa_paged_sparse_sdpa requires Hq ({hq}) divisible by Hkv ({hkv})"
        )));
    }
    if hb != 1 && hb != hq {
        return Err(RuntimeError::CxxException(format!(
            "qsa_paged_sparse_sdpa requires index heads ({hb}) == 1 or Hq ({hq})"
        )));
    }

    let out_dtype = q.dtype();
    if b == 0 || q_len == 0 || num_pages == 0 || total_seq_len <= 0 {
        return Ok(InlineArray::zeros(&[b, hq, q_len, d], out_dtype.as_i32()));
    }
    let grid_x = q_len.checked_mul(32).ok_or_else(|| {
        RuntimeError::CxxException("qsa_paged_sparse_sdpa grid dimension overflow".to_string())
    })?;
    let k_pages = if k_pages.dtype() == out_dtype {
        k_pages.clone()
    } else {
        k_pages.as_dtype(out_dtype.as_i32())
    };
    let v_pages = if v_pages.dtype() == out_dtype {
        v_pages.clone()
    } else {
        v_pages.as_dtype(out_dtype.as_i32())
    };
    let physical_slots = if physical_slots.dtype() == Dtype::Int32 {
        physical_slots.clone()
    } else {
        physical_slots.as_dtype(Dtype::Int32.as_i32())
    };
    let logical_blocks = if logical_blocks.dtype() == Dtype::Int32 {
        logical_blocks.clone()
    } else {
        logical_blocks.as_dtype(Dtype::Int32.as_i32())
    };
    let scale_arr = InlineArray::from_slice(&[scale], &[1]);
    let params = InlineArray::from_i32_slice_shaped(
        &[
            block_size,
            query_offset,
            total_seq_len,
            i32::from(is_causal),
        ],
        &[4],
    );

    let mut outputs = paged_sparse_sdpa_kernel().call(
        &[
            q,
            &k_pages,
            &v_pages,
            &physical_slots,
            &logical_blocks,
            &scale_arr,
            &params,
        ],
        &[(&[b, hq, q_len, d], out_dtype)],
        [grid_x, hq, b],
        [32, 1, 1],
        &[
            ("T", TemplateArg::Dtype(out_dtype)),
            ("D", TemplateArg::Int(d)),
        ],
    )?;
    outputs.pop().ok_or_else(|| {
        RuntimeError::CxxException("qsa_paged_sparse_sdpa missing output".to_string())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qsa_radix_select_matches_exact_topk_with_ties_negatives_and_neginf() {
        // 3 rows x 300 elements (> 256) with negatives, -inf, and duplicate ties.
        let mut data = Vec::with_capacity(3 * 300);
        for row in 0..3 {
            for i in 0..300 {
                let v = if i % 17 == 0 {
                    f32::NEG_INFINITY
                } else if i % 23 == 0 {
                    10.5 // deliberate ties across indices
                } else {
                    ((i as f32 * 1.37 + row as f32 * 0.7).sin()) * 20.0
                };
                data.push(v);
            }
        }
        let scores = InlineArray::from_slice(&data, &[1, 3, 300]);
        let k = 16;
        let selected = qsa_radix_select(&scores, k).unwrap();
        selected.eval();
        let got = selected.as_slice::<i32>();
        assert_eq!(selected.shape(), &[1, 3, k]);

        for row in 0..3 {
            let row_scores = &data[row * 300..(row + 1) * 300];
            let mut order: Vec<usize> = (0..300).collect();
            order.sort_by(|&a, &b| {
                row_scores[b]
                    .partial_cmp(&row_scores[a])
                    .unwrap()
                    .then_with(|| a.cmp(&b))
            });
            let expected: Vec<f32> = order[..k as usize]
                .iter()
                .map(|&idx| row_scores[idx])
                .collect();
            let row_got = &got[row * k as usize..(row + 1) * k as usize];
            let mut got_vals: Vec<f32> = row_got
                .iter()
                .map(|&idx| row_scores[idx as usize])
                .collect();
            got_vals.sort_by(|a, b| b.partial_cmp(a).unwrap());
            assert_eq!(got_vals, expected, "row {row} values mismatch");

            // Indices must all be distinct and in-range `0..300`.
            let uniq: std::collections::HashSet<i32> = row_got.iter().copied().collect();
            assert_eq!(
                uniq.len(),
                k as usize,
                "row {row} duplicate indices: {row_got:?}"
            );
            assert!(
                row_got.iter().all(|&i| (0..300).contains(&i)),
                "row {row} out-of-range indices: {row_got:?}"
            );
        }
    }

    #[test]
    fn qsa_sparse_sdpa_matches_dense_masked_sdpa_f32_and_f16() {
        let (b, hq, hkv, q_len, s_len, d, block_size) =
            (1i32, 4i32, 2i32, 5i32, 40i32, 64i32, 8i32);
        let query_offset = 32; // queries sit at positions 32..37
        let q_data: Vec<f32> = (0..(b * hq * q_len * d) as usize)
            .map(|i| ((i as f32 * 0.13).cos()) * 0.5)
            .collect();
        let k_data: Vec<f32> = (0..(b * hkv * s_len * d) as usize)
            .map(|i| ((i as f32 * 0.17).sin()) * 0.5)
            .collect();
        let v_data: Vec<f32> = (0..(b * hkv * s_len * d) as usize)
            .map(|i| ((i as f32 * 0.11).sin()) * 0.5)
            .collect();

        // Select 2 complete blocks per query plus its trailing tail block (block 4 = tokens 32..40).
        let idx_data: Vec<i32> = vec![
            0, 2, 4, // q=0 (pos 32 -> tokens 0..8, 16..24, 32..=32)
            1, 3, 4, // q=1 (pos 33 -> tokens 8..16, 24..32, 32..=33)
            0, 3, 4, // q=2
            1, 2, 4, // q=3
            2, 3, 4, // q=4
        ];
        let indices = InlineArray::from_slice(&idx_data, &[b, 1, q_len, 3]);
        let scale = (d as f32).powf(-0.5);

        for (dtype, tol) in [(Dtype::Float32, 1e-4f32), (Dtype::Float16, 5e-3f32)] {
            let q = InlineArray::from_slice(&q_data, &[b, hq, q_len, d]).as_dtype(dtype.as_i32());
            let k = InlineArray::from_slice(&k_data, &[b, hkv, s_len, d]).as_dtype(dtype.as_i32());
            let v = InlineArray::from_slice(&v_data, &[b, hkv, s_len, d]).as_dtype(dtype.as_i32());

            let sparse =
                qsa_sparse_sdpa(&q, &k, &v, &indices, scale, block_size, query_offset, true)
                    .unwrap();

            // Build reference additive mask [1, 1, Q, S]
            let mut mask = vec![f32::NEG_INFINITY; (q_len * s_len) as usize];
            for qi in 0..q_len as usize {
                let pos = query_offset as usize + qi;
                for &blk in &idx_data[qi * 3..(qi + 1) * 3] {
                    let start = (blk * block_size) as usize;
                    let end = (start + block_size as usize)
                        .min(pos + 1)
                        .min(s_len as usize);
                    for s in start..end {
                        mask[qi * s_len as usize + s] = 0.0;
                    }
                }
            }
            let mask_arr =
                InlineArray::from_slice(&mask, &[1, 1, q_len, s_len]).as_dtype(dtype.as_i32());
            let dense = crate::compat::fast::scaled_dot_product_attention_masked(
                &q,
                &k,
                &v,
                scale,
                Some(&mask_arr),
            );

            let diff = sparse
                .as_dtype(Dtype::Float32.as_i32())
                .subtract(&dense.as_dtype(Dtype::Float32.as_i32()))
                .abs()
                .max_axis(0, false)
                .max_axis(0, false)
                .max_axis(0, false)
                .max_axis(0, false);
            diff.eval();
            let max_err = diff.item::<f32>();
            assert!(
                max_err < tol,
                "sparse vs dense mismatch for {dtype:?}: max_err={max_err} (tol={tol})"
            );
        }
    }

    #[test]
    fn qsa_radix_select_handles_nan_signed_zero_and_empty_rows() {
        // NaN must sort strictly below -inf; -0.0 and +0.0 canonicalize equally.
        let scores = InlineArray::from_slice(
            &[f32::NAN, f32::NEG_INFINITY, -0.0f32, 1.5f32, 0.0f32],
            &[1, 5],
        );
        let top4 = qsa_radix_select(&scores, 4).unwrap();
        top4.eval();
        let mut got = top4.as_slice::<i32>().to_vec();
        got.sort_unstable();
        assert_eq!(got, vec![1, 2, 3, 4]);

        // -0.0 vs +0.0 tie must pick earliest index (0) first.
        let signed_zeros = InlineArray::from_slice(&[-0.0f32, 0.0f32], &[1, 2]);
        let top1 = qsa_radix_select(&signed_zeros, 1).unwrap();
        top1.eval();
        assert_eq!(top1.as_slice::<i32>(), &[0]);

        // Empty batch dimension returns zero-element array without dispatching an empty grid.
        let empty = InlineArray::zeros(&[0, 16], Dtype::Float32.as_i32());
        let empty_top = qsa_radix_select(&empty, 4).unwrap();
        empty_top.eval();
        assert_eq!(empty_top.shape(), &[0, 4]);
    }

    #[test]
    fn qsa_sparse_sdpa_accepts_strided_noncontiguous_kv_and_all_masked_query() {
        let (b, hq, hkv, q_len, s_len, d, block_size) =
            (1i32, 2i32, 1i32, 2i32, 16i32, 64i32, 8i32);
        let q_data: Vec<f32> = (0..(b * hq * q_len * d) as usize)
            .map(|i| ((i as f32 * 0.13).cos()) * 0.5)
            .collect();
        // Construct K/V as [B, S, Hkv, D] and transpose to non-contiguous [B, Hkv, S, D].
        let k_raw: Vec<f32> = (0..(b * s_len * hkv * d) as usize)
            .map(|i| ((i as f32 * 0.17).sin()) * 0.5)
            .collect();
        let v_raw: Vec<f32> = (0..(b * s_len * hkv * d) as usize)
            .map(|i| ((i as f32 * 0.11).sin()) * 0.5)
            .collect();
        let q = InlineArray::from_slice(&q_data, &[b, hq, q_len, d]);
        let k_strided =
            InlineArray::from_slice(&k_raw, &[b, s_len, hkv, d]).transpose_axes(&[0, 2, 1, 3]);
        let v_strided =
            InlineArray::from_slice(&v_raw, &[b, s_len, hkv, d]).transpose_axes(&[0, 2, 1, 3]);

        // Row 0 has a valid block, row 1 is completely masked out (-1, -1).
        let indices = InlineArray::from_slice(&[0i32, 1, -1, -1], &[b, 1, q_len, 2]);
        let scale = (d as f32).powf(-0.5);
        k_strided.eval();
        v_strided.eval();
        let sparse = qsa_sparse_sdpa(
            &q, &k_strided, &v_strided, &indices, scale, block_size, 8, true,
        )
        .unwrap();

        let k_contig = k_strided.reshape(&[b, hkv, s_len, d]);
        let v_contig = v_strided.reshape(&[b, hkv, s_len, d]);
        let dense = qsa_sparse_sdpa(
            &q, &k_contig, &v_contig, &indices, scale, block_size, 8, true,
        )
        .unwrap();

        let diff = sparse
            .subtract(&dense)
            .abs()
            .max_axis(0, false)
            .max_axis(0, false)
            .max_axis(0, false)
            .max_axis(0, false);
        diff.eval();
        assert!(diff.item::<f32>() < 1e-6);

        // Verify all-masked row 1 produces finite zeros (no NaN from -inf - -inf).
        sparse.eval();
        let row1 = sparse.slice(&[0, 0, 1, 0], &[1, hq, 2, d]);
        let has_nan = row1.abs().sum_all();
        has_nan.eval();
        assert_eq!(has_nan.item::<f32>(), 0.0);
    }

    #[test]
    fn qsa_paged_sparse_sdpa_matches_contiguous_qsa_sparse_sdpa() {
        let (b, hq, hkv, block_size, total_seq_len, d) = (1i32, 4i32, 2i32, 8i32, 37i32, 64i32);
        let num_blocks = (total_seq_len + block_size - 1) / block_size; // 5 blocks (block 4 has 5 tokens)
        let padded_len = num_blocks * block_size;
        let k_data: Vec<f32> = (0..(b * hkv * total_seq_len * d) as usize)
            .map(|i| ((i as f32 * 0.17).sin()) * 0.5)
            .collect();
        let v_data: Vec<f32> = (0..(b * hkv * total_seq_len * d) as usize)
            .map(|i| ((i as f32 * 0.11).cos()) * 0.5)
            .collect();

        // Pack into padded [num_blocks, Hkv, block_size, D] and scramble block order.
        let mut k_padded = vec![0.0f32; (hkv * padded_len * d) as usize];
        let mut v_padded = vec![0.0f32; (hkv * padded_len * d) as usize];
        for h in 0..hkv as usize {
            for t in 0..total_seq_len as usize {
                let src_off = (h * total_seq_len as usize + t) * d as usize;
                let blk = t / block_size as usize;
                let dt = t % block_size as usize;
                let dst_off = ((blk * hkv as usize + h) * block_size as usize + dt) * d as usize;
                k_padded[dst_off..dst_off + d as usize]
                    .copy_from_slice(&k_data[src_off..src_off + d as usize]);
                v_padded[dst_off..dst_off + d as usize]
                    .copy_from_slice(&v_data[src_off..src_off + d as usize]);
            }
        }
        let perm = [3usize, 0, 4, 1, 2]; // logical block -> physical page slot
        let mut slot_of_logical = [0i32; 5];
        let mut k_pages_vec = vec![0.0f32; (num_blocks * hkv * block_size * d) as usize];
        let mut v_pages_vec = vec![0.0f32; (num_blocks * hkv * block_size * d) as usize];
        let page_elems = (hkv * block_size * d) as usize;
        for (phys, &logical) in perm.iter().enumerate() {
            slot_of_logical[logical] = phys as i32;
            k_pages_vec[phys * page_elems..(phys + 1) * page_elems]
                .copy_from_slice(&k_padded[logical * page_elems..(logical + 1) * page_elems]);
            v_pages_vec[phys * page_elems..(phys + 1) * page_elems]
                .copy_from_slice(&v_padded[logical * page_elems..(logical + 1) * page_elems]);
        }

        let scale = (d as f32).powf(-0.5);
        for (q_len, query_offset, log_vec) in [
            // Prefill across 4 tokens sitting at positions 33..37 (partial block 4).
            (4i32, 33i32, vec![0, 2, 4, 1, 3, 4, 0, -1, 4, 2, 3, 4]),
            // Single-token decode at position 36.
            (1i32, 36i32, vec![1, 3, 4]),
        ] {
            let phys_vec: Vec<i32> = log_vec
                .iter()
                .map(|&lb| {
                    if lb < 0 {
                        -1
                    } else {
                        slot_of_logical[lb as usize]
                    }
                })
                .collect();
            let q_data: Vec<f32> = (0..(b * hq * q_len * d) as usize)
                .map(|i| ((i as f32 * 0.13).cos()) * 0.5)
                .collect();

            for (dtype, tol) in [(Dtype::Float32, 1e-4f32), (Dtype::Float16, 5e-3f32)] {
                let q =
                    InlineArray::from_slice(&q_data, &[b, hq, q_len, d]).as_dtype(dtype.as_i32());
                let k = InlineArray::from_slice(&k_data, &[b, hkv, total_seq_len, d])
                    .as_dtype(dtype.as_i32());
                let v = InlineArray::from_slice(&v_data, &[b, hkv, total_seq_len, d])
                    .as_dtype(dtype.as_i32());
                let k_pages =
                    InlineArray::from_slice(&k_pages_vec, &[num_blocks, hkv, block_size, d])
                        .as_dtype(dtype.as_i32());
                let v_pages =
                    InlineArray::from_slice(&v_pages_vec, &[num_blocks, hkv, block_size, d])
                        .as_dtype(dtype.as_i32());
                let logical_arr = InlineArray::from_slice(&log_vec, &[b, 1, q_len, 3]);
                let physical_arr = InlineArray::from_slice(&phys_vec, &[b, 1, q_len, 3]);

                let ref_out = qsa_sparse_sdpa(
                    &q,
                    &k,
                    &v,
                    &logical_arr,
                    scale,
                    block_size,
                    query_offset,
                    true,
                )
                .unwrap();
                let paged_out = qsa_paged_sparse_sdpa(
                    &q,
                    &k_pages,
                    &v_pages,
                    &physical_arr,
                    &logical_arr,
                    scale,
                    block_size,
                    query_offset,
                    total_seq_len,
                    true,
                )
                .unwrap();

                let diff = paged_out
                    .as_dtype(Dtype::Float32.as_i32())
                    .subtract(&ref_out.as_dtype(Dtype::Float32.as_i32()))
                    .abs()
                    .max_axis(0, false)
                    .max_axis(0, false)
                    .max_axis(0, false)
                    .max_axis(0, false);
                diff.eval();
                let max_err = diff.item::<f32>();
                assert!(
                    max_err < tol,
                    "paged vs contiguous mismatch for {dtype:?} (q_len={q_len}): max_err={max_err}"
                );
            }
        }
    }
}
