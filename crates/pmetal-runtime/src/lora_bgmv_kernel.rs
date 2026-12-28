//! Punica-style batched GEMV (BGMV) Metal kernels for multi-LoRA serving.
//!
//! Executes heterogeneous-rank LoRA adapters (plus base-model pass-through
//! tokens with `adapter_id == -1`, rsLoRA scaling, and static precomputed DoRA
//! row scales) over contiguous ragged weight slabs in two dispatches:
//!
//! 1. `pmetal_bgmv_shrink`: `tmp[m, r] = dot(x[m, :], A[aid][r, :])` (`f32`).
//! 2. `pmetal_bgmv_expand_add`: `out[m, n] = (y[m, n] + scale[aid] * sum_r tmp[m, r] * B_T[aid][r, n]) * dora[aid, n]`.
//!
//! Zero rank or adapter-count template arguments: only `T` is specialized, so
//! each dtype compiles exactly 1 PSO regardless of active ranks or adapters.

use crate::compat::{Array, Dtype, Exception};
use crate::{MetalKernel, TemplateArg};
use std::sync::OnceLock;

const HEADER: &str = r#"
#pragma METAL fp contract(off)
"#;

const BGMV_SHRINK_SOURCE: &str = r#"
    uint lane = thread_position_in_threadgroup.x;
    int r = int(thread_position_in_grid.y);
    int m = int(thread_position_in_grid.z);

    int M = x_shape[0];
    int K = x_shape[1];
    int max_rank = iparams[0];
    if (m >= M || r >= max_rank) {
        return;
    }

    int aid = token_adapter[m];
    ulong out_idx = ulong(m) * ulong(max_rank) + ulong(r);
    if (aid < 0 || r >= ranks[aid]) {
        if (lane == 0u) {
            tmp[out_idx] = 0.0f;
        }
        return;
    }

    ulong x_base = ulong(m) * ulong(K);
    ulong a_base = ulong(a_offsets[aid]) + ulong(r) * ulong(K);

    float partial = 0.0f;
    for (int k = int(lane); k < K; k += 32) {
        partial = fma(static_cast<float>(x[x_base + ulong(k)]),
                      static_cast<float>(a_slab[a_base + ulong(k)]),
                      partial);
    }
    float dot = simd_sum(partial);
    if (lane == 0u) {
        tmp[out_idx] = dot;
    }
"#;

const BGMV_EXPAND_ADD_SOURCE: &str = r#"
    int n = int(thread_position_in_grid.x);
    int m = int(thread_position_in_grid.y);

    int M = y_shape[0];
    int N = y_shape[1];
    int max_rank = iparams[0];
    int has_any_dora = iparams[1];
    if (m >= M || n >= N) {
        return;
    }

    ulong out_idx = ulong(m) * ulong(N) + ulong(n);
    float base_val = static_cast<float>(y[out_idx]);
    int aid = token_adapter[m];
    if (aid < 0) {
        out[out_idx] = static_cast<T>(base_val);
        return;
    }

    int rank = ranks[aid];
    ulong tmp_base = ulong(m) * ulong(max_rank);
    ulong b_base = ulong(b_offsets[aid]);

    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) {
        float tv = tmp[tmp_base + ulong(r)];
        float bv = static_cast<float>(b_t_slab[b_base + ulong(r) * ulong(N) + ulong(n)]);
        acc = fma(tv, bv, acc);
    }

    float val = fma(scales[aid], acc, base_val);
    if (has_any_dora != 0 && has_dora[aid] != 0) {
        val *= dora_scales[ulong(aid) * ulong(N) + ulong(n)];
    }
    out[out_idx] = static_cast<T>(val);
"#;

fn bgmv_shrink_kernel() -> &'static MetalKernel {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::new(
            "pmetal_bgmv_shrink",
            &[
                "x",
                "a_slab",
                "token_adapter",
                "a_offsets",
                "ranks",
                "iparams",
            ],
            &["tmp"],
            BGMV_SHRINK_SOURCE,
            HEADER,
        )
        .expect("pmetal_bgmv_shrink MetalKernel definition")
    })
}

fn bgmv_expand_add_kernel() -> &'static MetalKernel {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::new(
            "pmetal_bgmv_expand_add",
            &[
                "y",
                "tmp",
                "b_t_slab",
                "token_adapter",
                "b_offsets",
                "ranks",
                "scales",
                "dora_scales",
                "has_dora",
                "iparams",
            ],
            &["out"],
            BGMV_EXPAND_ADD_SOURCE,
            HEADER,
        )
        .expect("pmetal_bgmv_expand_add MetalKernel definition")
    })
}

/// Apply ragged multi-LoRA shrink + fused expand-add via Punica BGMV kernels.
///
/// # Shapes
/// - `x`: `[M, K]` float tensor (matching `y` dtype)
/// - `y`: `[M, N]` base linear output
/// - `a_slab`: 1D ragged slab containing contiguous `[r_i, K]` row-major `A` matrices
/// - `b_t_slab`: 1D ragged slab containing contiguous `[r_i, N]` row-major `B^T` matrices
/// - `token_adapter`: `[M]` `Int32` dense slot index per row (`-1` for base model)
/// - `a_offsets`, `b_offsets`, `ranks`: `[A]` `Int32`
/// - `scales`: `[A]` `Float32`
/// - `dora_scales`: `[A, N]` `Float32` (unused entries ignored when `has_dora[i] == 0`)
/// - `has_dora`: `[A]` `Int32` (`0` or `1`)
#[allow(clippy::too_many_arguments)]
pub fn bgmv_lora_add(
    x: &Array,
    y: &Array,
    a_slab: &Array,
    b_t_slab: &Array,
    token_adapter: &Array,
    a_offsets: &Array,
    b_offsets: &Array,
    ranks: &Array,
    scales: &Array,
    dora_scales: &Array,
    has_dora: &Array,
    max_rank: i32,
    has_any_dora: bool,
) -> Result<Array, Exception> {
    if x.ndim() != 2 || y.ndim() != 2 {
        return Err(Exception::custom(format!(
            "bgmv_lora_add: x and y must be 2D [M, K]/[M, N], got {:?} and {:?}",
            x.shape(),
            y.shape()
        )));
    }
    let m = x.dim(0);
    let n = y.dim(1);
    let dtype = y.dtype();
    if !matches!(dtype, Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16) {
        return Err(Exception::custom(format!(
            "bgmv_lora_add: unsupported dtype {dtype:?}"
        )));
    }
    if y.dim(0) != m || token_adapter.dim(0) != m {
        return Err(Exception::custom(
            "bgmv_lora_add: row count mismatch across x, y, and token_adapter",
        ));
    }
    if m == 0 || n == 0 || max_rank <= 0 {
        return Ok(y.clone());
    }

    let x_cast = if x.dtype() == dtype {
        x.clone()
    } else {
        x.as_dtype(dtype.as_i32())
    };
    let a_cast = if a_slab.dtype() == dtype {
        a_slab.clone()
    } else {
        a_slab.as_dtype(dtype.as_i32())
    };
    let bt_cast = if b_t_slab.dtype() == dtype {
        b_t_slab.clone()
    } else {
        b_t_slab.as_dtype(dtype.as_i32())
    };

    let shrink_iparams = Array::from_i32_slice(&[max_rank]);
    let tmp_shape = [m, max_rank];
    let mut shrink_out = bgmv_shrink_kernel()
        .call(
            &[
                &x_cast,
                &a_cast,
                token_adapter,
                a_offsets,
                ranks,
                &shrink_iparams,
            ],
            &[(&tmp_shape[..], Dtype::Float32)],
            [32, max_rank, m],
            [32, 1, 1],
            &[("T", TemplateArg::Dtype(dtype))],
        )
        .map_err(|e| Exception::custom(e.to_string()))?;
    let tmp = shrink_out
        .pop()
        .ok_or_else(|| Exception::custom("pmetal_bgmv_shrink returned no output"))?;

    let expand_iparams = Array::from_i32_slice(&[max_rank, i32::from(has_any_dora)]);
    let out_shape = [m, n];
    let tg_x = n.clamp(1, 256);
    let mut expand_out = bgmv_expand_add_kernel()
        .call(
            &[
                y,
                &tmp,
                &bt_cast,
                token_adapter,
                b_offsets,
                ranks,
                scales,
                dora_scales,
                has_dora,
                &expand_iparams,
            ],
            &[(&out_shape[..], dtype)],
            [n, m, 1],
            [tg_x, 1, 1],
            &[("T", TemplateArg::Dtype(dtype))],
        )
        .map_err(|e| Exception::custom(e.to_string()))?;

    expand_out
        .pop()
        .ok_or_else(|| Exception::custom("pmetal_bgmv_expand_add returned no output"))
}
