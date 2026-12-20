//! Fused Metal EXLR8 v2/v4 dequantization and register-dequantizing GEMV
//! kernels (cached `OnceLock<MetalKernel>` fast-path).

use super::{EXLR8_FUSED_GEMV_MAX_M, EXLR8_TILE_SIZE, Exlr8Version};
use crate::compat::Dtype;
use crate::error::{RuntimeError, RuntimeResult};
use crate::{InlineArray, MetalKernel, TemplateArg};
use std::sync::OnceLock;

/// Maximum batch rows dispatched directly through the fused GEMV kernel grid Z.
const MAX_DIRECT_GEMV_BATCH: i32 = 32_768;

const HEADER: &str = r#"
#pragma METAL fp contract(off)
"#;

const V2_DEQUANT_SOURCE: &str = r#"
    uint tile_col = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    uint rows = uint(packed_shape[0]);
    uint tiles_per_row = uint(packed_shape[1]);
    if (tile_col >= tiles_per_row || row >= rows) {
        return;
    }

    uint groups_per_row = uint(scales_shape[1]);
    ulong tile_idx = ulong(row) * ulong(tiles_per_row) + ulong(tile_col);
    uint32_t word = packed[tile_idx];
    uint base_col = tile_col * 16u;
    float scale = static_cast<float>(
        scales[ulong(row) * ulong(groups_per_row) + ulong(base_col / uint(GROUP_SIZE))]
    );
    ulong out_base = tile_idx * 16ul;

    uint state = 0u;
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) {
        uint sym = (word >> (2u * j)) & 0x3u;
        uint idx = ((state & 0xFu) << 2u) | sym;
        state = idx & 0xFu;
        float w = static_cast<float>(codebook[idx]) * scale;
        out[out_base + ulong(j)] = static_cast<T>(w);
    }
"#;

const V4_DEQUANT_SOURCE: &str = r#"
    uint tile_col = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    uint rows = uint(packed_shape[0]);
    uint words_per_row = uint(packed_shape[1]);
    uint tiles_per_row = words_per_row >> 1u;
    if (tile_col >= tiles_per_row || row >= rows) {
        return;
    }

    uint groups_per_row = uint(scales_shape[1]);
    ulong word_base = ulong(row) * ulong(words_per_row) + ulong(tile_col) * 2ul;
    uint32_t w0 = packed[word_base];
    uint32_t w1 = packed[word_base + 1ul];
    uint base_col = tile_col * 16u;
    float scale = static_cast<float>(
        scales[ulong(row) * ulong(groups_per_row) + ulong(base_col / uint(GROUP_SIZE))]
    );
    ulong out_base = (ulong(row) * ulong(tiles_per_row) + ulong(tile_col)) * 16ul;

    uint state = 0u;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        uint sym = (w0 >> (4u * j)) & 0xFu;
        uint idx = ((state & 0xFu) << 4u) | sym;
        state = sym;
        float w = static_cast<float>(codebook[idx]) * scale;
        out[out_base + ulong(j)] = static_cast<T>(w);
    }
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        uint sym = (w1 >> (4u * j)) & 0xFu;
        uint idx = ((state & 0xFu) << 4u) | sym;
        state = sym;
        float w = static_cast<float>(codebook[idx]) * scale;
        out[out_base + 8ul + ulong(j)] = static_cast<T>(w);
    }
"#;

const V2_GEMV_SOURCE: &str = r#"
    uint tid = thread_position_in_threadgroup.x;
    uint row = thread_position_in_grid.y;
    uint batch_row = thread_position_in_grid.z;
    uint rows = uint(packed_shape[0]);
    uint tiles_per_row = uint(packed_shape[1]);
    uint m_rows = uint(x_shape[0]);
    if (tid >= 32u || row >= rows || batch_row >= m_rows) {
        return;
    }

    uint inp = tiles_per_row * 16u;
    uint groups_per_row = uint(scales_shape[1]);
    ulong x_base = ulong(batch_row) * ulong(inp);
    ulong p_base = ulong(row) * ulong(tiles_per_row);
    ulong s_base = ulong(row) * ulong(groups_per_row);

    float acc = 0.0f;
    for (uint tile_col = tid; tile_col < tiles_per_row; tile_col += 32u) {
        uint32_t word = packed[p_base + ulong(tile_col)];
        uint base_col = tile_col * 16u;
        float scale = static_cast<float>(scales[s_base + ulong(base_col / uint(GROUP_SIZE))]);
        uint state = 0u;
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            uint sym = (word >> (2u * j)) & 0x3u;
            uint idx = ((state & 0xFu) << 2u) | sym;
            state = idx & 0xFu;
            float w_val = static_cast<float>(codebook[idx]) * scale;
            float x_val = static_cast<float>(x[x_base + ulong(base_col + j)]);
            acc = fma(w_val, x_val, acc);
        }
    }

    acc = simd_sum(acc);
    if (thread_index_in_simdgroup == 0) {
        out[ulong(batch_row) * ulong(rows) + ulong(row)] = static_cast<T>(acc);
    }
"#;

const V4_GEMV_SOURCE: &str = r#"
    uint tid = thread_position_in_threadgroup.x;
    uint row = thread_position_in_grid.y;
    uint batch_row = thread_position_in_grid.z;
    uint rows = uint(packed_shape[0]);
    uint words_per_row = uint(packed_shape[1]);
    uint tiles_per_row = words_per_row >> 1u;
    uint m_rows = uint(x_shape[0]);
    if (tid >= 32u || row >= rows || batch_row >= m_rows) {
        return;
    }

    uint inp = tiles_per_row * 16u;
    uint groups_per_row = uint(scales_shape[1]);
    ulong x_base = ulong(batch_row) * ulong(inp);
    ulong p_base = ulong(row) * ulong(words_per_row);
    ulong s_base = ulong(row) * ulong(groups_per_row);

    float acc = 0.0f;
    for (uint tile_col = tid; tile_col < tiles_per_row; tile_col += 32u) {
        ulong w_off = p_base + ulong(tile_col) * 2ul;
        uint32_t w0 = packed[w_off];
        uint32_t w1 = packed[w_off + 1ul];
        uint base_col = tile_col * 16u;
        float scale = static_cast<float>(scales[s_base + ulong(base_col / uint(GROUP_SIZE))]);
        uint state = 0u;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            uint sym = (w0 >> (4u * j)) & 0xFu;
            uint idx = ((state & 0xFu) << 4u) | sym;
            state = sym;
            float w_val = static_cast<float>(codebook[idx]) * scale;
            float x_val = static_cast<float>(x[x_base + ulong(base_col + j)]);
            acc = fma(w_val, x_val, acc);
        }
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            uint sym = (w1 >> (4u * j)) & 0xFu;
            uint idx = ((state & 0xFu) << 4u) | sym;
            state = sym;
            float w_val = static_cast<float>(codebook[idx]) * scale;
            float x_val = static_cast<float>(x[x_base + ulong(base_col + 8u + j)]);
            acc = fma(w_val, x_val, acc);
        }
    }

    acc = simd_sum(acc);
    if (thread_index_in_simdgroup == 0) {
        out[ulong(batch_row) * ulong(rows) + ulong(row)] = static_cast<T>(acc);
    }
"#;

fn v2_dequant_kernel() -> &'static MetalKernel {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::new(
            "pmetal_exlr8_v2_dequant",
            &["packed", "scales", "codebook"],
            &["out"],
            V2_DEQUANT_SOURCE,
            HEADER,
        )
        .expect("pmetal_exlr8_v2_dequant kernel source has no NUL byte")
    })
}

fn v4_dequant_kernel() -> &'static MetalKernel {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::new(
            "pmetal_exlr8_v4_dequant",
            &["packed", "scales", "codebook"],
            &["out"],
            V4_DEQUANT_SOURCE,
            HEADER,
        )
        .expect("pmetal_exlr8_v4_dequant kernel source has no NUL byte")
    })
}

fn v2_gemv_kernel() -> &'static MetalKernel {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::new(
            "pmetal_exlr8_v2_gemv",
            &["x", "packed", "scales", "codebook"],
            &["out"],
            V2_GEMV_SOURCE,
            HEADER,
        )
        .expect("pmetal_exlr8_v2_gemv kernel source has no NUL byte")
    })
}

fn v4_gemv_kernel() -> &'static MetalKernel {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        MetalKernel::new(
            "pmetal_exlr8_v4_gemv",
            &["x", "packed", "scales", "codebook"],
            &["out"],
            V4_GEMV_SOURCE,
            HEADER,
        )
        .expect("pmetal_exlr8_v4_gemv kernel source has no NUL byte")
    })
}

fn is_supported_float_dtype(dtype: Dtype) -> bool {
    matches!(dtype, Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16)
}

fn validate_device_weights(
    version: Exlr8Version,
    packed: &InlineArray,
    scales: &InlineArray,
    codebook: &InlineArray,
    group_size: i32,
    out_dtype: Dtype,
) -> RuntimeResult<(i32, i32, i32)> {
    if !is_supported_float_dtype(out_dtype) {
        return Err(RuntimeError::CxxException(format!(
            "EXLR8 output dtype must be Float32/Float16/Bfloat16, got {out_dtype:?}"
        )));
    }
    if packed.is_tracer() || scales.is_tracer() || codebook.is_tracer() {
        return Err(RuntimeError::CxxException(
            "EXLR8 custom Metal kernels do not support traced autograd arrays".to_string(),
        ));
    }
    if group_size <= 0 || !(group_size as usize).is_multiple_of(EXLR8_TILE_SIZE) {
        return Err(RuntimeError::CxxException(format!(
            "EXLR8 group_size ({group_size}) must be a positive multiple of {EXLR8_TILE_SIZE}"
        )));
    }
    if packed.ndim() != 2 || packed.dtype() != Dtype::Uint32 {
        return Err(RuntimeError::CxxException(format!(
            "EXLR8 packed weights must be 2D Uint32, got {:?} {:?}",
            packed.shape(),
            packed.dtype()
        )));
    }
    if scales.ndim() != 2 || !is_supported_float_dtype(scales.dtype()) {
        return Err(RuntimeError::CxxException(format!(
            "EXLR8 scales must be 2D float, got {:?} {:?}",
            scales.shape(),
            scales.dtype()
        )));
    }
    if codebook.ndim() != 1
        || !is_supported_float_dtype(codebook.dtype())
        || codebook.size() != version.codebook_len()
    {
        return Err(RuntimeError::CxxException(format!(
            "EXLR8 v{} codebook must be 1D float of length {}, got {:?} {:?}",
            version.as_u8(),
            version.codebook_len(),
            codebook.shape(),
            codebook.dtype()
        )));
    }

    let rows = packed.dim(0);
    let words_per_row = packed.dim(1);
    if rows < 0 || words_per_row < 0 {
        return Err(RuntimeError::CxxException(format!(
            "EXLR8 negative packed shape {:?}",
            packed.shape()
        )));
    }
    if version == Exlr8Version::V4 && words_per_row % 2 != 0 {
        return Err(RuntimeError::CxxException(format!(
            "EXLR8 v4 packed width ({words_per_row}) must be an even number of u32 words"
        )));
    }
    let tiles_per_row = match version {
        Exlr8Version::V2 => words_per_row,
        Exlr8Version::V4 => words_per_row / 2,
    };
    let in_features = tiles_per_row
        .checked_mul(EXLR8_TILE_SIZE as i32)
        .ok_or_else(|| {
            RuntimeError::CxxException("EXLR8 in_features dimension overflow".to_string())
        })?;
    if in_features > 0 && in_features % group_size != 0 {
        return Err(RuntimeError::CxxException(format!(
            "EXLR8 in_features ({in_features}) must be divisible by group_size ({group_size})"
        )));
    }
    let groups_per_row = if in_features == 0 {
        0
    } else {
        in_features / group_size
    };
    if scales.dim(0) != rows || scales.dim(1) != groups_per_row {
        return Err(RuntimeError::CxxException(format!(
            "EXLR8 scales shape {:?} does not match expected [{rows}, {groups_per_row}]",
            scales.shape()
        )));
    }

    Ok((rows, tiles_per_row, in_features))
}

/// Fused Metal EXLR8 v2/v4 trellis dequantization into a dense `[rows, in_features]`
/// array in `out_dtype`.
pub fn exlr8_dequant(
    version: Exlr8Version,
    packed: &InlineArray,
    scales: &InlineArray,
    codebook: &InlineArray,
    group_size: i32,
    out_dtype: Dtype,
) -> RuntimeResult<InlineArray> {
    let (rows, tiles_per_row, in_features) =
        validate_device_weights(version, packed, scales, codebook, group_size, out_dtype)?;
    let out_shape = [rows, in_features];
    if rows == 0 || in_features == 0 {
        return Ok(InlineArray::zeros(&out_shape, out_dtype.as_i32()));
    }

    let tg_x = tiles_per_row.clamp(1, 32);
    let tg_y = (256 / tg_x).clamp(1, rows);
    let kernel = match version {
        Exlr8Version::V2 => v2_dequant_kernel(),
        Exlr8Version::V4 => v4_dequant_kernel(),
    };
    let mut outputs = kernel.call(
        &[packed, scales, codebook],
        &[(&out_shape[..], out_dtype)],
        [tiles_per_row, rows, 1],
        [tg_x, tg_y, 1],
        &[
            ("T", TemplateArg::Dtype(out_dtype)),
            ("GROUP_SIZE", TemplateArg::Int(group_size)),
        ],
    )?;
    outputs.pop().ok_or_else(|| {
        RuntimeError::CxxException("EXLR8 dequant kernel returned no output".to_string())
    })
}

/// Fused Metal EXLR8 v2/v4 register-dequantizing GEMV (`x @ dequant(W)^T`).
///
/// Supports arbitrary leading dimensions on `x` (`[..., in_features]` ->
/// `[..., out_features]`) including non-contiguous transposed inputs (MLX
/// materializes row-contiguous inputs on launch) and zero-sized edge shapes.
pub fn exlr8_gemv(
    version: Exlr8Version,
    x: &InlineArray,
    packed: &InlineArray,
    scales: &InlineArray,
    codebook: &InlineArray,
    group_size: i32,
    out_dtype: Dtype,
) -> RuntimeResult<InlineArray> {
    if x.is_tracer() {
        return Err(RuntimeError::CxxException(
            "EXLR8 fused GEMV kernel does not support traced autograd inputs".to_string(),
        ));
    }
    if x.ndim() < 1 || !is_supported_float_dtype(x.dtype()) {
        return Err(RuntimeError::CxxException(format!(
            "EXLR8 GEMV input x must be >=1D float, got {:?} {:?}",
            x.shape(),
            x.dtype()
        )));
    }
    let (rows, _tiles_per_row, in_features) =
        validate_device_weights(version, packed, scales, codebook, group_size, out_dtype)?;
    let x_last = x.dim(-1);
    if x_last != in_features {
        return Err(RuntimeError::CxxException(format!(
            "EXLR8 GEMV input last dim ({x_last}) does not match weight in_features ({in_features})"
        )));
    }

    let lead_shape = &x.shape()[..x.ndim() as usize - 1];
    let mut out_shape = lead_shape.to_vec();
    out_shape.push(rows);

    let m_usize = if in_features == 0 {
        lead_shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(usize::try_from(d).ok()?))
            .ok_or_else(|| {
                RuntimeError::CxxException("EXLR8 GEMV leading shape overflow".to_string())
            })?
    } else {
        x.size() / (in_features as usize)
    };
    if m_usize == 0 || rows == 0 || in_features == 0 {
        return Ok(InlineArray::zeros(&out_shape, out_dtype.as_i32()));
    }

    let m = i32::try_from(m_usize).map_err(|_| {
        RuntimeError::CxxException(format!("EXLR8 GEMV batch rows {m_usize} exceed i32::MAX"))
    })?;
    if m > MAX_DIRECT_GEMV_BATCH {
        let w = exlr8_dequant(version, packed, scales, codebook, group_size, out_dtype)?;
        let x_cast = if x.dtype() == out_dtype {
            x.clone()
        } else {
            x.as_dtype(out_dtype.as_i32())
        };
        return Ok(x_cast.matmul(&w.t()));
    }

    let x_2d = if x.ndim() == 2 {
        x.clone()
    } else {
        x.reshape(&[m, in_features])
    };
    let flat_out_shape = [m, rows];
    let grid_y = ((rows + 3) / 4) * 4;
    let kernel = match version {
        Exlr8Version::V2 => v2_gemv_kernel(),
        Exlr8Version::V4 => v4_gemv_kernel(),
    };
    let mut outputs = kernel.call(
        &[&x_2d, packed, scales, codebook],
        &[(&flat_out_shape[..], out_dtype)],
        [32, grid_y, m],
        [32, 4, 1],
        &[
            ("T", TemplateArg::Dtype(out_dtype)),
            ("GROUP_SIZE", TemplateArg::Int(group_size)),
        ],
    )?;
    let flat = outputs.pop().ok_or_else(|| {
        RuntimeError::CxxException("EXLR8 GEMV kernel returned no output".to_string())
    })?;
    if x.ndim() == 2 {
        Ok(flat)
    } else {
        Ok(flat.reshape(&out_shape))
    }
}

/// Dispatch EXLR8 linear multiplication (`x @ dequant(W)^T`), selecting the
/// zero-materialization fused GEMV kernel for decode / small batches
/// (`M <= EXLR8_FUSED_GEMV_MAX_M`) and fused dequant + GEMM for large prefill
/// batches.
pub fn exlr8_matmul(
    version: Exlr8Version,
    x: &InlineArray,
    packed: &InlineArray,
    scales: &InlineArray,
    codebook: &InlineArray,
    group_size: i32,
    out_dtype: Dtype,
) -> RuntimeResult<InlineArray> {
    if x.ndim() < 1 {
        return Err(RuntimeError::CxxException(
            "EXLR8 matmul requires x.ndim() >= 1".to_string(),
        ));
    }
    let last = x.dim(-1);
    let m = if last > 0 {
        x.size() / (last as usize)
    } else {
        0
    };
    if m <= EXLR8_FUSED_GEMV_MAX_M {
        exlr8_gemv(version, x, packed, scales, codebook, group_size, out_dtype)
    } else {
        if !is_supported_float_dtype(x.dtype()) {
            return Err(RuntimeError::CxxException(format!(
                "EXLR8 matmul input x must be float, got {:?}",
                x.dtype()
            )));
        }
        let w = exlr8_dequant(version, packed, scales, codebook, group_size, out_dtype)?;
        let in_features = w.dim(1);
        if last != in_features {
            return Err(RuntimeError::CxxException(format!(
                "EXLR8 matmul input last dim ({last}) does not match weight in_features ({in_features})"
            )));
        }
        let x_cast = if x.dtype() == out_dtype {
            x.clone()
        } else {
            x.as_dtype(out_dtype.as_i32())
        };
        Ok(x_cast.matmul(&w.t()))
    }
}
