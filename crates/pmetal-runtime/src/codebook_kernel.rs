//! Fused 4-bit codebook (NF4 / custom 16-level LUT) dequantization kernel:
//! one Metal dispatch per layer instead of 6 MLX ops and 4 full `[out, in]`
//! transient buffers.
//!
//! Each thread unpacks one packed `uint32` word (8 × 4-bit codes, lowest bits
//! first, matching MLX's 4-bit layout), looks up the 16-entry codebook table,
//! multiplies by the group `absmax` scale, and writes 8 coalesced output
//! elements in the layer's compute dtype (`f32`, `f16`, or `bf16`).
//!
//! Because `packed`, `absmax`, and `table` are frozen (non-traced) during both
//! inference and QLoRA fine-tuning, this fused kernel accelerates both NF4
//! inference and NF4 QLoRA training forward/backward passes seamlessly, falling
//! back to the op-based path automatically if any input is traced by autograd.

use crate::compat::Dtype;
use crate::error::RuntimeResult;
use crate::{InlineArray, MetalKernel, TemplateArg};
use std::sync::OnceLock;

const HEADER: &str = r#"
#pragma METAL fp contract(off)
#include <metal_simdgroup_matrix>
"#;

const SOURCE: &str = r#"
    uint word_col = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    uint words_per_row = uint(packed_shape[1]);
    uint rows = uint(packed_shape[0]);
    if (word_col >= words_per_row || row >= rows) {
        return;
    }

    uint word_idx = row * words_per_row + word_col;
    uint32_t word = packed[word_idx];
    uint base_col = word_col * 8u;
    uint out_base = word_idx * 8u;
    uint groups_per_row = uint(absmax_shape[1]);
    uint absmax_row_base = row * groups_per_row;

    if ((GROUP_SIZE & 7) == 0) {
        float scale = static_cast<float>(absmax[absmax_row_base + (base_col / uint(GROUP_SIZE))]);
        #pragma unroll
        for (uint j = 0; j < 8u; j++) {
            uint code = (word >> (4u * j)) & 0xFu;
            out[out_base + j] = static_cast<T>(static_cast<float>(table[code]) * scale);
        }
    } else {
        #pragma unroll
        for (uint j = 0; j < 8u; j++) {
            uint code = (word >> (4u * j)) & 0xFu;
            float scale = static_cast<float>(absmax[absmax_row_base + ((base_col + j) / uint(GROUP_SIZE))]);
            out[out_base + j] = static_cast<T>(static_cast<float>(table[code]) * scale);
        }
    }
"#;

const GEMV_SOURCE: &str = r#"
    uint tid = thread_position_in_threadgroup.x;
    uint row = thread_position_in_grid.y;
    uint batch_row = thread_position_in_grid.z;
    uint rows = uint(packed_shape[0]);
    uint words_per_row = uint(packed_shape[1]);
    uint m_rows = uint(x_shape[0]);
    if (tid >= 32u || row >= rows || batch_row >= m_rows) {
        return;
    }

    uint inp = words_per_row * 8u;
    uint groups_per_row = uint(absmax_shape[1]);
    uint x_base = batch_row * inp;
    uint w_base = row * words_per_row;
    uint s_base = row * groups_per_row;

    float acc = 0.0f;
    if ((GROUP_SIZE & 7) == 0) {
        for (uint word_col = tid; word_col < words_per_row; word_col += 32u) {
            uint32_t word = packed[w_base + word_col];
            uint base_col = word_col * 8u;
            float scale = static_cast<float>(absmax[s_base + (base_col / uint(GROUP_SIZE))]);
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) {
                uint code = (word >> (4u * j)) & 0xFu;
                float w_val = static_cast<float>(table[code]) * scale;
                float x_val = static_cast<float>(x[x_base + base_col + j]);
                acc = fma(w_val, x_val, acc);
            }
        }
    } else {
        for (uint word_col = tid; word_col < words_per_row; word_col += 32u) {
            uint32_t word = packed[w_base + word_col];
            uint base_col = word_col * 8u;
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) {
                uint code = (word >> (4u * j)) & 0xFu;
                float scale = static_cast<float>(absmax[s_base + ((base_col + j) / uint(GROUP_SIZE))]);
                float w_val = static_cast<float>(table[code]) * scale;
                float x_val = static_cast<float>(x[x_base + base_col + j]);
                acc = fma(w_val, x_val, acc);
            }
        }
    }
    acc = simd_sum(acc);
    if (thread_index_in_simdgroup == 0) {
        out[batch_row * rows + row] = static_cast<T>(acc);
    }
"#;

const GEMM_SOURCE: &str = r#"
    uint tid = thread_index_in_simdgroup;
    uint n0 = threadgroup_position_in_grid.x * 16u;
    uint m0 = threadgroup_position_in_grid.y * 16u;
    uint m_rows = uint(x_shape[0]);
    uint inp = uint(x_shape[1]);
    uint n_rows = uint(packed_shape[0]);
    uint words_per_row = uint(packed_shape[1]);
    uint groups_per_row = uint(absmax_shape[1]);

    threadgroup float xs[16][16];
    threadgroup float ws[16][16];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < inp; k0 += 16u) {
        for (uint e = tid; e < 256u; e += 32u) {
            uint r = e >> 4;
            uint c = e & 15u;
            uint row_m = m0 + r;
            uint k_x = k0 + c;
            xs[r][c] = (row_m < m_rows && k_x < inp)
                ? static_cast<float>(x[row_m * inp + k_x])
                : 0.0f;

            uint w_row = n0 + r;
            if (w_row < n_rows && k_x < inp) {
                uint word_col = k_x >> 3;
                uint nibble = k_x & 7u;
                uint32_t word = packed[w_row * words_per_row + word_col];
                uint code = (word >> (4u * nibble)) & 0xFu;
                float scale = static_cast<float>(absmax[w_row * groups_per_row + (k_x / uint(GROUP_SIZE))]);
                ws[r][c] = static_cast<float>(table[code]) * scale;
            } else {
                ws[r][c] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 a00, a01, a10, a11;
        simdgroup_float8x8 b00, b01, b10, b11;
        simdgroup_load(a00, &xs[0][0], 16);
        simdgroup_load(a01, &xs[0][8], 16);
        simdgroup_load(a10, &xs[8][0], 16);
        simdgroup_load(a11, &xs[8][8], 16);

        // ws is stored [N_local, K_local]; transpose=true maps it to [K_local, N_local].
        simdgroup_load(b00, &ws[0][0], 16, ulong2(0, 0), true);
        simdgroup_load(b01, &ws[8][0], 16, ulong2(0, 0), true);
        simdgroup_load(b10, &ws[0][8], 16, ulong2(0, 0), true);
        simdgroup_load(b11, &ws[8][8], 16, ulong2(0, 0), true);

        simdgroup_multiply_accumulate(acc00, a00, b00, acc00);
        simdgroup_multiply_accumulate(acc00, a01, b10, acc00);
        simdgroup_multiply_accumulate(acc01, a00, b01, acc01);
        simdgroup_multiply_accumulate(acc01, a01, b11, acc01);
        simdgroup_multiply_accumulate(acc10, a10, b00, acc10);
        simdgroup_multiply_accumulate(acc10, a11, b10, acc10);
        simdgroup_multiply_accumulate(acc11, a10, b01, acc11);
        simdgroup_multiply_accumulate(acc11, a11, b11, acc11);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &xs[0][0], 16);
    simdgroup_store(acc01, &xs[0][8], 16);
    simdgroup_store(acc10, &xs[8][0], 16);
    simdgroup_store(acc11, &xs[8][8], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < 256u; e += 32u) {
        uint r = e >> 4;
        uint c = e & 15u;
        uint row_m = m0 + r;
        uint col_n = n0 + c;
        if (row_m < m_rows && col_n < n_rows) {
            out[row_m * n_rows + col_n] = static_cast<T>(xs[r][c]);
        }
    }
"#;

const GEMM_NT_SOURCE: &str = r#"
    uint tid = thread_index_in_simdgroup;
    uint k0 = threadgroup_position_in_grid.x * 16u;
    uint m0 = threadgroup_position_in_grid.y * 16u;
    uint m_rows = uint(dy_shape[0]);
    uint n_rows = uint(dy_shape[1]);
    uint words_per_row = uint(packed_shape[1]);
    uint inp = words_per_row * 8u;
    uint groups_per_row = uint(absmax_shape[1]);

    threadgroup float dys[16][16];
    threadgroup float ws[16][16];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint n0 = 0; n0 < n_rows; n0 += 16u) {
        for (uint e = tid; e < 256u; e += 32u) {
            uint r = e >> 4;
            uint c = e & 15u;
            uint row_m = m0 + r;
            uint n_dy = n0 + c;
            dys[r][c] = (row_m < m_rows && n_dy < n_rows)
                ? static_cast<float>(dy[row_m * n_rows + n_dy])
                : 0.0f;

            uint w_row = n0 + r;
            uint col_k = k0 + c;
            if (w_row < n_rows && col_k < inp) {
                uint word_col = col_k >> 3;
                uint nibble = col_k & 7u;
                uint32_t word = packed[w_row * words_per_row + word_col];
                uint code = (word >> (4u * nibble)) & 0xFu;
                float scale = static_cast<float>(absmax[w_row * groups_per_row + (col_k / uint(GROUP_SIZE))]);
                ws[r][c] = static_cast<float>(table[code]) * scale;
            } else {
                ws[r][c] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 a00, a01, a10, a11;
        simdgroup_float8x8 b00, b01, b10, b11;
        simdgroup_load(a00, &dys[0][0], 16);
        simdgroup_load(a01, &dys[0][8], 16);
        simdgroup_load(a10, &dys[8][0], 16);
        simdgroup_load(a11, &dys[8][8], 16);

        simdgroup_load(b00, &ws[0][0], 16);
        simdgroup_load(b01, &ws[0][8], 16);
        simdgroup_load(b10, &ws[8][0], 16);
        simdgroup_load(b11, &ws[8][8], 16);

        simdgroup_multiply_accumulate(acc00, a00, b00, acc00);
        simdgroup_multiply_accumulate(acc00, a01, b10, acc00);
        simdgroup_multiply_accumulate(acc01, a00, b01, acc01);
        simdgroup_multiply_accumulate(acc01, a01, b11, acc01);
        simdgroup_multiply_accumulate(acc10, a10, b00, acc10);
        simdgroup_multiply_accumulate(acc10, a11, b10, acc10);
        simdgroup_multiply_accumulate(acc11, a10, b01, acc11);
        simdgroup_multiply_accumulate(acc11, a11, b11, acc11);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &dys[0][0], 16);
    simdgroup_store(acc01, &dys[0][8], 16);
    simdgroup_store(acc10, &dys[8][0], 16);
    simdgroup_store(acc11, &dys[8][8], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < 256u; e += 32u) {
        uint r = e >> 4;
        uint c = e & 15u;
        uint row_m = m0 + r;
        uint col_k = k0 + c;
        if (row_m < m_rows && col_k < inp) {
            dx[row_m * inp + col_k] = static_cast<T>(dys[r][c]);
        }
    }
"#;

fn kernel() -> &'static MetalKernel {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::new(
            "pmetal_codebook_dequant_4bit",
            &["packed", "absmax", "table"],
            &["out"],
            SOURCE,
            HEADER,
        )
        .expect("the fused codebook dequant kernel's source has no NUL byte")
    })
}

fn gemv_kernel() -> &'static MetalKernel {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::new(
            "pmetal_codebook_gemv_4bit",
            &["x", "packed", "absmax", "table"],
            &["out"],
            GEMV_SOURCE,
            HEADER,
        )
        .expect("the fused codebook GEMV kernel's source has no NUL byte")
    })
}

fn gemm_kernel() -> &'static MetalKernel {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::new(
            "pmetal_codebook_gemm_4bit",
            &["x", "packed", "absmax", "table"],
            &["out"],
            GEMM_SOURCE,
            HEADER,
        )
        .expect("the fused codebook GEMM kernel's source has no NUL byte")
    })
}

#[cfg(test)]
fn gemm_nt_kernel() -> &'static MetalKernel {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::new(
            "pmetal_codebook_gemm_4bit_nt",
            &["dy", "packed", "absmax", "table"],
            &["dx"],
            GEMM_NT_SOURCE,
            HEADER,
        )
        .expect("the fused codebook GEMM NT kernel's source has no NUL byte")
    })
}

/// Returns `true` when the fused Metal kernel can dequantize `(packed, absmax,
/// table)` into `dtype` with `group_size`.
///
/// Declines autograd tracers (custom Metal kernels have no VJP), unsupported
/// dtypes, non-2D inputs, or empty tensors so the caller can fall back to the
/// op-based path.
pub(crate) fn can_use(
    packed: &InlineArray,
    absmax: &InlineArray,
    table: &InlineArray,
    group_size: i32,
    dtype: Dtype,
) -> bool {
    if !matches!(dtype, Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16) {
        return false;
    }
    if packed.is_tracer() || absmax.is_tracer() || table.is_tracer() {
        return false;
    }
    if packed.ndim() != 2 || absmax.ndim() != 2 || table.size() != 16 {
        return false;
    }
    if packed.dtype() != Dtype::Uint32 || group_size <= 0 {
        return false;
    }
    let rows = packed.dim(0);
    let words_per_row = packed.dim(1);
    if rows <= 0 || words_per_row <= 0 {
        return false;
    }
    let Some(inp) = words_per_row.checked_mul(8) else {
        return false;
    };
    if inp % group_size != 0 {
        return false;
    }
    absmax.dim(0) == rows && absmax.dim(1) == inp / group_size
}

/// Fused 4-bit codebook dequantization: unpacks `packed` (`uint32 [out, in/8]`),
/// indexes `table` (`T [16]`), and scales by `absmax` (`T [out, in/group_size]`)
/// into dense `T [out, in]` in a single Metal dispatch.
///
/// Caller must verify [`can_use`] and ensure `absmax` and `table` are already
/// cast to `dtype`.
pub(crate) fn dequantize_4bit(
    packed: &InlineArray,
    absmax: &InlineArray,
    table: &InlineArray,
    group_size: i32,
    dtype: Dtype,
) -> RuntimeResult<InlineArray> {
    let rows = packed.dim(0);
    let words_per_row = packed.dim(1);
    let inp = words_per_row * 8;
    let out_shape = [rows, inp];

    let tg_x = 32_i32.min(words_per_row).max(1);
    let tg_y = (256 / tg_x).min(rows).max(1);

    let mut outputs = kernel().call(
        &[packed, absmax, table],
        &[(&out_shape[..], dtype)],
        [words_per_row, rows, 1],
        [tg_x, tg_y, 1],
        &[
            ("T", TemplateArg::Dtype(dtype)),
            ("GROUP_SIZE", TemplateArg::Int(group_size)),
        ],
    )?;
    Ok(outputs.pop().expect("one output"))
}

/// Returns `true` when the fused register-dequant GEMV kernel can compute
/// `x @ dequant(packed, absmax, table)^T` directly without materializing
/// `[out, in]` in DRAM (decode / tiny-batch M <= 8).
pub(crate) fn can_use_gemv(
    x: &InlineArray,
    packed: &InlineArray,
    absmax: &InlineArray,
    table: &InlineArray,
    group_size: i32,
    dtype: Dtype,
) -> bool {
    if x.is_tracer() || x.dtype() != dtype || x.ndim() < 1 {
        return false;
    }
    if !can_use(packed, absmax, table, group_size, dtype) {
        return false;
    }
    let inp = packed.dim(1) * 8;
    if x.dim(x.ndim() - 1) != inp {
        return false;
    }
    let total = x.size();
    if total == 0 || (inp as usize) == 0 {
        return false;
    }
    let m = total / (inp as usize);
    (1..=8).contains(&m)
}

/// Fused 4-bit codebook register-dequantizing GEMV: computes `x @ W^T` in one
/// Metal dispatch for tiny batches (`M <= 8`), unpacking 4-bit weights in
/// registers without allocating `[out, in]` in DRAM.
pub(crate) fn gemv_4bit(
    x: &InlineArray,
    packed: &InlineArray,
    absmax: &InlineArray,
    table: &InlineArray,
    group_size: i32,
    dtype: Dtype,
) -> RuntimeResult<InlineArray> {
    let rows = packed.dim(0);
    let inp = packed.dim(1) * 8;
    let lead_shape = &x.shape()[..x.ndim() as usize - 1];
    let m = (x.size() / inp as usize) as i32;
    let x_2d = if x.ndim() == 2 {
        x.clone()
    } else {
        x.reshape(&[m, inp])
    };
    let flat_out_shape = [m, rows];
    let grid_y = ((rows + 3) / 4) * 4;

    let mut outputs = gemv_kernel().call(
        &[&x_2d, packed, absmax, table],
        &[(&flat_out_shape[..], dtype)],
        [32, grid_y, m],
        [32, 4, 1],
        &[
            ("T", TemplateArg::Dtype(dtype)),
            ("GROUP_SIZE", TemplateArg::Int(group_size)),
        ],
    )?;
    let flat = outputs.pop().expect("one output");
    if x.ndim() == 2 {
        Ok(flat)
    } else {
        let mut out_shape = lead_shape.to_vec();
        out_shape.push(rows);
        Ok(flat.reshape(&out_shape))
    }
}

/// Returns `true` when the tiled fused register-dequant GEMM kernel can compute
/// `x @ dequant(packed, absmax, table)^T` directly for batched inputs (`M > 8`)
/// without materializing `[out, in]` in DRAM.
pub(crate) fn can_use_gemm(
    x: &InlineArray,
    packed: &InlineArray,
    absmax: &InlineArray,
    table: &InlineArray,
    group_size: i32,
    dtype: Dtype,
) -> bool {
    if x.is_tracer() || x.dtype() != dtype || x.ndim() < 1 {
        return false;
    }
    if !can_use(packed, absmax, table, group_size, dtype) {
        return false;
    }
    let inp = packed.dim(1) * 8;
    if x.dim(x.ndim() - 1) != inp {
        return false;
    }
    let total = x.size();
    if total == 0 || (inp as usize) == 0 {
        return false;
    }
    let m = total / (inp as usize);
    m > 8
}

/// Tiled fused 4-bit codebook register-dequantizing GEMM: computes `x @ W^T` in
/// one Metal dispatch without allocating `[out, in]` in DRAM (`M > 8`).
pub(crate) fn gemm_4bit(
    x: &InlineArray,
    packed: &InlineArray,
    absmax: &InlineArray,
    table: &InlineArray,
    group_size: i32,
    dtype: Dtype,
) -> RuntimeResult<InlineArray> {
    let rows = packed.dim(0);
    let inp = packed.dim(1) * 8;
    let lead_shape = &x.shape()[..x.ndim() as usize - 1];
    let m = (x.size() / inp as usize) as i32;
    let x_2d = if x.ndim() == 2 {
        x.clone()
    } else {
        x.reshape(&[m, inp])
    };
    let flat_out_shape = [m, rows];
    let grid_x = ((rows + 15) / 16) * 32;
    let grid_y = (m + 15) / 16;

    let mut outputs = gemm_kernel().call(
        &[&x_2d, packed, absmax, table],
        &[(&flat_out_shape[..], dtype)],
        [grid_x, grid_y, 1],
        [32, 1, 1],
        &[
            ("T", TemplateArg::Dtype(dtype)),
            ("GROUP_SIZE", TemplateArg::Int(group_size)),
        ],
    )?;
    let flat = outputs.pop().expect("one output");
    if x.ndim() == 2 {
        Ok(flat)
    } else {
        let mut out_shape = lead_shape.to_vec();
        out_shape.push(rows);
        Ok(flat.reshape(&out_shape))
    }
}

/// Returns `true` when the non-transposed tiled fused 4-bit codebook GEMM
/// (`dY @ W`) can run directly without materializing `[out, in]` in DRAM.
#[cfg(test)]
pub(crate) fn can_use_gemm_nt(
    dy: &InlineArray,
    packed: &InlineArray,
    absmax: &InlineArray,
    table: &InlineArray,
    group_size: i32,
    dtype: Dtype,
) -> bool {
    if dy.is_tracer() || dy.dtype() != dtype || dy.ndim() < 1 {
        return false;
    }
    if !can_use(packed, absmax, table, group_size, dtype) {
        return false;
    }
    let rows = packed.dim(0);
    if dy.dim(dy.ndim() - 1) != rows {
        return false;
    }
    dy.size() > 0 && rows > 0
}

/// Tiled fused 4-bit codebook non-transposed GEMM: computes `dY @ W` in one
/// Metal dispatch without allocating `[out, in]` in DRAM.
#[cfg(test)]
pub(crate) fn gemm_4bit_nt(
    dy: &InlineArray,
    packed: &InlineArray,
    absmax: &InlineArray,
    table: &InlineArray,
    group_size: i32,
    dtype: Dtype,
) -> RuntimeResult<InlineArray> {
    let rows = packed.dim(0);
    let inp = packed.dim(1) * 8;
    let lead_shape = &dy.shape()[..dy.ndim() as usize - 1];
    let m = (dy.size() / rows as usize) as i32;
    let dy_2d = if dy.ndim() == 2 {
        dy.clone()
    } else {
        dy.reshape(&[m, rows])
    };
    let flat_out_shape = [m, inp];
    let grid_x = ((inp + 15) / 16) * 32;
    let grid_y = (m + 15) / 16;

    let mut outputs = gemm_nt_kernel().call(
        &[&dy_2d, packed, absmax, table],
        &[(&flat_out_shape[..], dtype)],
        [grid_x, grid_y, 1],
        [32, 1, 1],
        &[
            ("T", TemplateArg::Dtype(dtype)),
            ("GROUP_SIZE", TemplateArg::Int(group_size)),
        ],
    )?;
    let flat = outputs.pop().expect("one output");
    if dy.ndim() == 2 {
        Ok(flat)
    } else {
        let mut out_shape = lead_shape.to_vec();
        out_shape.push(inp);
        Ok(flat.reshape(&out_shape))
    }
}

/// Returns `true` when [`linear_fused`] can run a custom-VJP fused forward +
/// backward over frozen codebook weights `(packed, absmax, table)`.
pub(crate) fn can_use_linear_fused(
    x: &InlineArray,
    packed: &InlineArray,
    absmax: &InlineArray,
    table: &InlineArray,
    group_size: i32,
    dtype: Dtype,
) -> bool {
    if x.dtype() != dtype || x.ndim() < 1 || x.size() == 0 {
        return false;
    }
    if !can_use(packed, absmax, table, group_size, dtype) {
        return false;
    }
    let inp = packed.dim(1) * 8;
    x.dim(x.ndim() - 1) == inp
}

/// Custom-VJP fused 4-bit codebook linear projection (`x @ W^T`): runs
/// `gemv_4bit`/`gemm_4bit` on forward and `gemm_4bit_nt` on backward so
/// `[out, in]` dense weights are never materialized in DRAM during QLoRA
/// forward or backward passes.
pub(crate) fn linear_fused(
    x: &InlineArray,
    packed: &InlineArray,
    absmax: &InlineArray,
    table: &InlineArray,
    group_size: i32,
    dtype: Dtype,
) -> RuntimeResult<InlineArray> {
    use std::ffi::CString;

    static HEADER_C: OnceLock<CString> = OnceLock::new();
    static GEMV_C: OnceLock<CString> = OnceLock::new();
    static GEMM_C: OnceLock<CString> = OnceLock::new();
    static GEMM_NT_C: OnceLock<CString> = OnceLock::new();

    let header_c = HEADER_C.get_or_init(|| CString::new(HEADER).expect("no NUL in HEADER"));
    let gemv_c = GEMV_C.get_or_init(|| CString::new(GEMV_SOURCE).expect("no NUL in GEMV_SOURCE"));
    let gemm_c = GEMM_C.get_or_init(|| CString::new(GEMM_SOURCE).expect("no NUL in GEMM_SOURCE"));
    let gemm_nt_c =
        GEMM_NT_C.get_or_init(|| CString::new(GEMM_NT_SOURCE).expect("no NUL in GEMM_NT_SOURCE"));

    InlineArray::codebook_linear_fused(
        x, packed, absmax, table, group_size, dtype, header_c, gemv_c, gemm_c, gemm_nt_c,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compat::{
        Array, Dtype, Linear, ModuleParameters, ModuleParametersExt, quant_scheme::NF4_CODEBOOK,
    };
    use crate::inline_array::value_and_grad;

    /// Reference op-based dequantization (identical to the pre-kernel path).
    fn reference_dequant(
        packed: &Array,
        absmax: &Array,
        table: &Array,
        group_size: i32,
        dtype: Dtype,
    ) -> Array {
        let (out, inp) = (packed.dim(0), packed.dim(1) * 8);
        let groups = inp / group_size;
        let code_groups = inp / 32;
        let bf16 = Dtype::Bfloat16;
        let codes = packed.dequantize(
            &crate::compat::ops::ones(&[out, code_groups], bf16),
            &crate::compat::ops::zeros(&[out, code_groups], bf16),
            32,
            4,
        );
        table
            .as_dtype(dtype.as_i32())
            .take_axis(&codes.as_dtype(Dtype::Uint32.as_i32()), 0)
            .reshape(&[out, groups, group_size])
            .multiply(&absmax.as_dtype(dtype.as_i32()).expand_dims(-1))
            .reshape(&[out, inp])
    }

    fn max_abs_diff(a: &Array, b: &Array) -> f32 {
        let diff = a
            .as_dtype(Dtype::Float32.as_i32())
            .subtract(&b.as_dtype(Dtype::Float32.as_i32()))
            .abs()
            .max(None);
        diff.eval();
        diff.item_f32()
    }

    #[test]
    fn fused_codebook_matches_reference_across_dtypes_and_group_sizes() {
        let out_rows = 37_i32;
        let inp_cols = 256_i32;
        let total = (out_rows * inp_cols) as usize;
        let weights_f32: Vec<f32> = (0..total)
            .map(|i| ((i as f32 * 0.137).sin()) * 0.8 + ((i as f32 * 0.031).cos()) * 0.3)
            .collect();

        for &dtype in &[Dtype::Float32, Dtype::Float16, Dtype::Bfloat16] {
            for &group_size in &[32_i32, 64, 128] {
                let w = Array::from_f32_slice(&weights_f32, &[out_rows, inp_cols])
                    .as_dtype(dtype.as_i32());
                let mut linear = Linear::from_weight(w, None);
                linear
                    .quantize_codebook(&NF4_CODEBOOK, group_size, false)
                    .expect("quantize_codebook");

                let quant = linear.quant.as_ref().expect("quant");
                let codebook = quant.codebook.as_ref().expect("codebook");
                let absmax_t = quant.scales.as_dtype(dtype.as_i32());
                let table_t = codebook.values.as_dtype(dtype.as_i32());

                assert!(can_use(
                    &linear.weight.value,
                    &absmax_t,
                    &table_t,
                    group_size,
                    dtype
                ));

                let fused =
                    dequantize_4bit(&linear.weight.value, &absmax_t, &table_t, group_size, dtype)
                        .expect("fused dequant");
                let expected =
                    reference_dequant(&linear.weight.value, &absmax_t, &table_t, group_size, dtype);
                fused.eval();
                expected.eval();

                let diff = max_abs_diff(&fused, &expected);
                assert!(
                    diff <= 1e-6,
                    "dtype={dtype:?} group_size={group_size}: max_abs_diff={diff}"
                );
            }
        }
    }

    #[test]
    fn fused_codebook_double_quant_and_custom_table_match_reference() {
        let custom_lut: [f32; 16] = [
            -1.0, -0.82, -0.66, -0.52, -0.38, -0.25, -0.13, -0.04, 0.0, 0.05, 0.14, 0.27, 0.41,
            0.57, 0.76, 1.0,
        ];
        // 64 * (512/64) = 512 absmax values -> divisible by ABSMAX_GROUP (256)
        let out_rows = 64_i32;
        let inp_cols = 512_i32;
        let weights_f32: Vec<f32> = (0..(out_rows * inp_cols) as usize)
            .map(|i| ((i as f32 * 0.073).sin()) * 1.2)
            .collect();
        let w = Array::from_f32_slice(&weights_f32, &[out_rows, inp_cols])
            .as_dtype(Dtype::Bfloat16.as_i32());
        let mut linear = Linear::from_weight(w, None);
        linear
            .quantize_codebook(&custom_lut, 64, true)
            .expect("double quant codebook");

        let via_linear = linear.dense_weight();
        via_linear.eval();

        let quant = linear.quant.as_ref().expect("quant");
        let codebook = quant.codebook.as_ref().expect("codebook");
        let (scales, biases) = codebook.absmax_packing.as_ref().expect("double quant");
        let absmax = quant
            .scales
            .dequantize(scales, biases, 64, 8)
            .reshape(&[out_rows, inp_cols / 64]);
        let expected = reference_dequant(
            &linear.weight.value,
            &absmax,
            &codebook.values,
            64,
            Dtype::Bfloat16,
        );
        expected.eval();

        let diff = max_abs_diff(&via_linear, &expected);
        assert!(diff <= 1e-6, "double-quant max_abs_diff={diff}");
    }

    #[test]
    fn qlora_backward_through_fused_codebook_base_matches_unfused_dense() {
        let out_rows = 32_i32;
        let inp_cols = 64_i32;
        let weights_f32: Vec<f32> = (0..(out_rows * inp_cols) as usize)
            .map(|i| ((i as f32 * 0.19).cos()) * 0.5)
            .collect();
        let w = Array::from_f32_slice(&weights_f32, &[out_rows, inp_cols])
            .as_dtype(Dtype::Float32.as_i32());

        let mut qlora = Linear::from_weight(w, None);
        qlora
            .quantize_codebook(&NF4_CODEBOOK, 64, false)
            .expect("quantize nf4");
        qlora.attach_lora(4, 8.0, false).expect("attach lora");

        // Build an exact dense twin with the same dequantized base + same LoRA adapter.
        let dense_twin = Linear {
            weight: crate::compat::Param::new(qlora.dense_weight()),
            bias: crate::compat::Param::new(None),
            adapter: qlora.adapter.clone(),
            quant: None,
            qat: None,
            tp: None,
            multi_adapter: None,
        };

        let x = Array::from_f32_slice(
            &(0..(2 * inp_cols) as usize)
                .map(|i| ((i as f32 * 0.23).sin()) * 0.7)
                .collect::<Vec<_>>(),
            &[2, inp_cols],
        );

        let eval_grads = |layer: &Linear| -> (f32, Vec<Array>) {
            let adapter = layer.adapter.as_ref().expect("adapter");
            let a_init = adapter.a.clone();
            let b_init = adapter.b.clone();
            let (val, grads) = value_and_grad(
                |args: &[InlineArray]| {
                    let mut l = layer.clone();
                    if let Some(ad) = l.adapter.as_deref_mut() {
                        ad.a = args[0].clone();
                        ad.b = args[1].clone();
                    }
                    let y = l.forward(&args[2]).expect("forward");
                    y.square().mean(None)
                },
                &[a_init, b_init],
                std::slice::from_ref(&x),
            );
            val.eval();
            for g in &grads {
                g.eval();
            }
            (val.item_f32(), grads)
        };

        let (loss_q, grads_q) = eval_grads(&qlora);
        let (loss_d, grads_d) = eval_grads(&dense_twin);

        assert!(
            (loss_q - loss_d).abs() <= 1e-6,
            "loss mismatch: qlora={loss_q} dense={loss_d}"
        );
        assert!(
            max_abs_diff(&grads_q[0], &grads_d[0]) <= 1e-5,
            "grad_a mismatch"
        );
        assert!(
            max_abs_diff(&grads_q[1], &grads_d[1]) <= 1e-5,
            "grad_b mismatch"
        );
        // Sanity check that gradients are non-trivial (adapter B gets nonzero grad even at B=0).
        let norm_b = grads_q[1].abs().sum(None);
        norm_b.eval();
        assert!(norm_b.item_f32() > 1e-4, "expected non-zero grad_b");

        // Ensure ModuleParameters sees only trainable LoRA params (base stays frozen).
        assert_eq!(qlora.flatten_trainable_params().len(), 2);
        assert!(qlora.trainable_parameters().contains_key("lora_a"));
    }

    #[test]
    fn fused_codebook_gemv_matches_dequant_matmul_across_batches_dtypes_and_double_quant() {
        let out_rows = 41_i32;
        let inp_cols = 512_i32;
        let weights_f32: Vec<f32> = (0..(out_rows * inp_cols) as usize)
            .map(|i| ((i as f32 * 0.113).sin()) * 0.7)
            .collect();

        for &(dtype, tol) in &[
            (Dtype::Float32, 1e-4f32),
            (Dtype::Float16, 2e-2f32),
            (Dtype::Bfloat16, 4e-2f32),
        ] {
            for &group_size in &[32_i32, 64, 128] {
                let w = Array::from_f32_slice(&weights_f32, &[out_rows, inp_cols])
                    .as_dtype(dtype.as_i32());
                let mut linear = Linear::from_weight(w, None);
                linear
                    .quantize_codebook(&NF4_CODEBOOK, group_size, group_size == 64)
                    .expect("quantize nf4");

                let dense_w = linear.dense_weight();
                for &m in &[1_i32, 2, 4, 8] {
                    let x_data: Vec<f32> = (0..(m * inp_cols) as usize)
                        .map(|i| ((i as f32 * 0.17).cos()) * 0.5)
                        .collect();
                    let x =
                        Array::from_f32_slice(&x_data, &[1, m, inp_cols]).as_dtype(dtype.as_i32());
                    let got = linear.forward(&x).expect("gemv forward");
                    let expected = x.matmul(&dense_w.transpose_axes(&[1, 0]));
                    got.eval();
                    expected.eval();
                    let diff = max_abs_diff(&got, &expected);
                    assert!(
                        diff <= tol,
                        "dtype={dtype:?} group_size={group_size} m={m}: max_abs_diff={diff} > {tol}"
                    );
                }
            }
        }
    }

    #[test]
    fn fused_codebook_gemv_works_with_lora_and_bias_and_autograd() {
        let out_rows = 33_i32;
        let inp_cols = 128_i32;
        let weights_f32: Vec<f32> = (0..(out_rows * inp_cols) as usize)
            .map(|i| ((i as f32 * 0.09).sin()) * 0.6)
            .collect();
        let w = Array::from_f32_slice(&weights_f32, &[out_rows, inp_cols])
            .as_dtype(Dtype::Float32.as_i32());
        let bias = Array::from_f32_slice(
            &(0..out_rows)
                .map(|i| (i as f32 - 16.0) * 0.01)
                .collect::<Vec<_>>(),
            &[out_rows],
        );

        let mut qlora = Linear::from_weight(w, Some(bias.clone()));
        qlora
            .quantize_codebook(&NF4_CODEBOOK, 64, false)
            .expect("quantize nf4");
        qlora.attach_lora(4, 8.0, false).expect("attach lora");
        if let Some(ad) = qlora.adapter.as_deref_mut() {
            ad.b = Array::ones_f32(&[out_rows, 4]).multiply(&Array::from_f32(0.05));
        }

        let dense_twin = Linear {
            weight: crate::compat::Param::new(qlora.dense_weight()),
            bias: crate::compat::Param::new(Some(bias)),
            adapter: qlora.adapter.clone(),
            quant: None,
            qat: None,
            tp: None,
            multi_adapter: None,
        };

        let x = Array::from_f32_slice(
            &(0..(2 * 3 * inp_cols) as usize)
                .map(|i| ((i as f32 * 0.13).cos()) * 0.4)
                .collect::<Vec<_>>(),
            &[2, 3, inp_cols],
        );

        let y_q = qlora.forward(&x).expect("qlora forward");
        let y_d = dense_twin.forward(&x).expect("dense forward");
        y_q.eval();
        y_d.eval();
        let diff = max_abs_diff(&y_q, &y_d);
        assert!(diff <= 1e-4, "lora+bias gemv max_abs_diff={diff}");
    }

    #[test]
    fn fused_codebook_gemm_and_gemm_nt_match_dense_across_m_and_dtypes() {
        let out_rows = 41_i32;
        let inp_cols = 256_i32;
        let weights_f32: Vec<f32> = (0..(out_rows * inp_cols) as usize)
            .map(|i| ((i as f32 * 0.113).sin()) * 0.65)
            .collect();

        for &(dtype, tol) in &[
            (Dtype::Float32, 1e-4f32),
            (Dtype::Float16, 2e-2f32),
            (Dtype::Bfloat16, 4e-2f32),
        ] {
            let w =
                Array::from_f32_slice(&weights_f32, &[out_rows, inp_cols]).as_dtype(dtype.as_i32());
            let mut linear = Linear::from_weight(w, None);
            linear
                .quantize_codebook(&NF4_CODEBOOK, 64, false)
                .expect("quantize nf4");

            let quant = linear.quant.as_ref().expect("quant");
            let codebook = quant.codebook.as_ref().expect("codebook");
            let absmax_t = quant.scales.as_dtype(dtype.as_i32());
            let table_t = codebook.values.as_dtype(dtype.as_i32());
            let dense_w = linear.dense_weight();

            for &m in &[16_i32, 64, 129] {
                let x_data: Vec<f32> = (0..(m * inp_cols) as usize)
                    .map(|i| ((i as f32 * 0.071).cos()) * 0.45)
                    .collect();
                let x = Array::from_f32_slice(&x_data, &[m, inp_cols]).as_dtype(dtype.as_i32());
                assert!(can_use_gemm(
                    &x,
                    &linear.weight.value,
                    &absmax_t,
                    &table_t,
                    64,
                    dtype
                ));
                let got = gemm_4bit(&x, &linear.weight.value, &absmax_t, &table_t, 64, dtype)
                    .expect("gemm_4bit");
                let expected = x.matmul(&dense_w.transpose_axes(&[1, 0]));
                got.eval();
                expected.eval();
                let diff = max_abs_diff(&got, &expected);
                assert!(
                    diff <= tol,
                    "gemm_4bit dtype={dtype:?} m={m}: max_abs_diff={diff} > {tol}"
                );

                // Non-transposed backward contraction dY @ W
                let dy_data: Vec<f32> = (0..(m * out_rows) as usize)
                    .map(|i| ((i as f32 * 0.097).sin()) * 0.4)
                    .collect();
                let dy = Array::from_f32_slice(&dy_data, &[m, out_rows]).as_dtype(dtype.as_i32());
                assert!(can_use_gemm_nt(
                    &dy,
                    &linear.weight.value,
                    &absmax_t,
                    &table_t,
                    64,
                    dtype
                ));
                let got_dx =
                    gemm_4bit_nt(&dy, &linear.weight.value, &absmax_t, &table_t, 64, dtype)
                        .expect("gemm_4bit_nt");
                let expected_dx = dy.matmul(&dense_w);
                got_dx.eval();
                expected_dx.eval();
                let dx_diff = max_abs_diff(&got_dx, &expected_dx);
                assert!(
                    dx_diff <= tol,
                    "gemm_4bit_nt dtype={dtype:?} m={m}: max_abs_diff={dx_diff} > {tol}"
                );
            }
        }
    }

    #[test]
    fn fused_codebook_linear_custom_vjp_matches_dense_qlora_m64() {
        let out_rows = 48_i32;
        let inp_cols = 128_i32;
        let m = 64_i32;
        let weights_f32: Vec<f32> = (0..(out_rows * inp_cols) as usize)
            .map(|i| ((i as f32 * 0.13).cos()) * 0.45)
            .collect();

        for &(dtype, tol) in &[(Dtype::Float32, 1e-4f32), (Dtype::Bfloat16, 4e-2f32)] {
            let w =
                Array::from_f32_slice(&weights_f32, &[out_rows, inp_cols]).as_dtype(dtype.as_i32());
            let mut qlora = Linear::from_weight(w, None);
            qlora
                .quantize_codebook(&NF4_CODEBOOK, 64, false)
                .expect("quantize nf4");
            qlora.attach_lora(8, 16.0, false).expect("attach lora");
            if let Some(ad) = qlora.adapter.as_deref_mut() {
                ad.b = Array::ones_f32(&[out_rows, 8]).multiply(&Array::from_f32(0.03));
            }

            let dense_twin = Linear {
                weight: crate::compat::Param::new(qlora.dense_weight()),
                bias: crate::compat::Param::new(None),
                adapter: qlora.adapter.clone(),
                quant: None,
                qat: None,
                tp: None,
                multi_adapter: None,
            };

            let x = Array::from_f32_slice(
                &(0..(m * inp_cols) as usize)
                    .map(|i| ((i as f32 * 0.17).sin()) * 0.5)
                    .collect::<Vec<_>>(),
                &[2, m / 2, inp_cols],
            )
            .as_dtype(dtype.as_i32());

            let eval_all = |layer: &Linear| -> (f32, Vec<Array>) {
                let ad = layer.adapter.as_ref().unwrap();
                let a0 = ad.a.clone();
                let b0 = ad.b.clone();
                let (val, grads) = value_and_grad(
                    |args: &[InlineArray]| {
                        let mut l = layer.clone();
                        if let Some(a) = l.adapter.as_deref_mut() {
                            a.a = args[1].clone();
                            a.b = args[2].clone();
                        }
                        let y = l.forward(&args[0]).expect("forward");
                        y.square().mean(None)
                    },
                    &[x.clone(), a0, b0],
                    &[],
                );
                val.eval();
                for g in &grads {
                    g.eval();
                }
                (val.item_f32(), grads)
            };

            let (loss_q, grads_q) = eval_all(&qlora);
            let (loss_d, grads_d) = eval_all(&dense_twin);
            assert!(
                (loss_q - loss_d).abs() <= tol,
                "dtype={dtype:?} loss mismatch: {loss_q} vs {loss_d}"
            );
            for (idx, name) in ["dx", "da", "db"].iter().enumerate() {
                let d = max_abs_diff(&grads_q[idx], &grads_d[idx]);
                assert!(
                    d <= tol,
                    "dtype={dtype:?} {name} mismatch: max_abs_diff={d} > {tol}"
                );
            }
        }
    }
}
