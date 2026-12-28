//! Component decoding, pre-quantized copying, and affine quantization writers.

#[allow(unused_imports)]
use super::*;

// ─────────────────────────────────────────────────────────────────────────────
// Component write helpers
// ─────────────────────────────────────────────────────────────────────────────

pub(super) fn ensure_shard_reader<'a>(
    sn: &str,
    model_dir: &Path,
    shard_readers: &'a mut HashMap<String, ShardReader>,
) -> Result<&'a mut ShardReader> {
    const MAX_OPEN_SHARDS: usize = 64;
    if !shard_readers.contains_key(sn) {
        if shard_readers.len() >= MAX_OPEN_SHARDS
            && let Some(evict) = shard_readers.keys().next().cloned()
        {
            shard_readers.remove(&evict);
        }
        let sn_path = Path::new(sn);
        if sn_path.is_absolute()
            || sn_path.components().any(|c| {
                matches!(
                    c,
                    std::path::Component::ParentDir
                        | std::path::Component::RootDir
                        | std::path::Component::Prefix(_)
                )
            })
        {
            bail!(
                "Unsafe shard path `{sn}` in safetensors index escapes {}",
                model_dir.display()
            );
        }
        let shard_path = model_dir.join(sn_path);
        let reader = ShardReader::open(&shard_path)?;
        shard_readers.insert(sn.to_string(), reader);
    }
    Ok(shard_readers
        .get_mut(sn)
        .expect("shard just inserted into cache"))
}

/// Copy raw pre-quantized tensor bytes (verbatim for `U32` weights / `BF16` scales & biases,
/// converting `F16` scales/biases to `BF16` as needed).
pub(super) fn copy_prequantized_component(
    file: &mut fs::File,
    shard_reader: &mut ShardReader,
    source: &TensorSource,
    field: ComponentField,
    component: &ExpertComponent,
    file_offset: u64,
) -> Result<()> {
    if let Some(ref slice) = source.slice
        && (slice.transpose || slice.interleave_phase.is_some())
    {
        bail!(
            "Pre-quantized transposed/interleaved expert slices are not supported for `{}`",
            source.key
        );
    }

    match shard_reader.read_matrix_data(source)? {
        Some(view) => {
            let data = if matches!(field, ComponentField::Scales | ComponentField::Biases)
                && view.dtype == safetensors::Dtype::F16
            {
                let bf16: Vec<u16> = view
                    .data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| f32_to_bf16(f16_to_f32(u16::from_le_bytes(*b))))
                    .collect();
                u16_slice_to_bytes(&bf16)
            } else {
                view.data
            };
            if data.len() != component.size {
                bail!(
                    "Size mismatch for `{}`: layout expects {} bytes, tensor has {} bytes",
                    source.key,
                    component.size,
                    data.len()
                );
            }
            file.seek(std::io::SeekFrom::Start(file_offset))?;
            file.write_all(&data)?;
        }
        None => {
            write_zeros(file, file_offset, component.size)?;
        }
    }

    Ok(())
}

pub(super) fn decode_scalar_slice_to_f32(
    dtype: safetensors::Dtype,
    raw: &[u8],
    key: &str,
) -> Result<Vec<f32>> {
    use safetensors::Dtype;
    match dtype {
        Dtype::F32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()),
        Dtype::BF16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32::from_bits((u16::from_le_bytes(*b) as u32) << 16))
            .collect()),
        Dtype::F16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f16_to_f32(u16::from_le_bytes(*b)))
            .collect()),
        dt => bail!("Unsupported dtype {dt:?} for tensor `{key}`"),
    }
}

pub(super) fn decode_affine_to_f32(
    weight: &MatrixDataView,
    scales: &MatrixDataView,
    biases: Option<&MatrixDataView>,
    key: &str,
    bits: u32,
    group_size: usize,
) -> Result<(usize, usize, Vec<f32>)> {
    if weight.dtype != safetensors::Dtype::U32 {
        bail!(
            "Expected U32 packed weight for `{key}`, got {:?}",
            weight.dtype
        );
    }
    let pf = 32 / bits as usize;
    let out_dim = weight.rows;
    let packed_cols = weight.cols;
    let in_dim = packed_cols * pf;
    let n_groups = in_dim.div_ceil(group_size);
    let mask = (1u32 << bits) - 1;

    let words: Vec<u32> = weight
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    let scales_f32 = decode_scalar_slice_to_f32(scales.dtype, &scales.data, key)?;
    let biases_f32 = match biases {
        Some(b) => decode_scalar_slice_to_f32(b.dtype, &b.data, key)?,
        None => vec![0.0f32; out_dim * n_groups],
    };

    let mut out = vec![0.0f32; out_dim * in_dim];
    for r in 0..out_dim {
        for c in 0..in_dim {
            let word = words[r * packed_cols + c / pf];
            let shift = (c % pf) as u32 * bits;
            let q = ((word >> shift) & mask) as f32;
            let g = r * n_groups + c / group_size;
            out[r * in_dim + c] = q * scales_f32[g] + biases_f32[g];
        }
    }
    Ok((out_dim, in_dim, out))
}

pub(super) fn quantize_and_write_source(
    file: &mut fs::File,
    shard_reader: &mut ShardReader,
    source: &TensorSource,
    weight_component: &ExpertComponent,
    weight_file_offset: u64,
    bits: PackedBits,
    group_size: usize,
) -> Result<()> {
    let view = shard_reader
        .read_matrix_data(source)?
        .ok_or_else(|| anyhow::anyhow!("Tensor not found: `{}`", source.key))?;
    quantize_and_write_matrix(
        file,
        &view,
        &source.key,
        weight_component,
        weight_file_offset,
        bits,
        group_size,
    )
}

pub(super) fn quantize_and_write_matrix(
    file: &mut fs::File,
    view: &MatrixDataView,
    weight_key: &str,
    weight_component: &ExpertComponent,
    weight_file_offset: u64,
    bits: PackedBits,
    group_size: usize,
) -> Result<()> {
    if view.dtype == safetensors::Dtype::U8 {
        bail!(
            "Unsupported U8 dtype (e.g. NVFP4/MXFP8) for weight tensor `{weight_key}`; \
             pack from BF16/F16/F32 or MLX affine weights"
        );
    }
    let weights_f32 = decode_scalar_slice_to_f32(view.dtype, &view.data, weight_key)?;
    quantize_and_write_f32(
        file,
        &weights_f32,
        view.rows,
        view.cols,
        weight_key,
        weight_component,
        weight_file_offset,
        bits,
        group_size,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn quantize_and_write_f32(
    file: &mut fs::File,
    weights_f32: &[f32],
    out_dim: usize,
    in_dim: usize,
    weight_key: &str,
    weight_component: &ExpertComponent,
    weight_file_offset: u64,
    bits: PackedBits,
    group_size: usize,
) -> Result<()> {
    let pf = bits.pack_factor(); // values packed per uint32
    let bit_width = bits.bit_width();
    let max_q = ((1u32 << bit_width) - 1) as f32;

    // Derived dimensions.
    let n_groups_per_row = in_dim.div_ceil(group_size);
    // packed_cols assumes in_dim is divisible by pf (guaranteed by model design).
    let packed_cols = in_dim / pf;
    let weight_u32_count = out_dim * packed_cols;
    let sb_count = out_dim * n_groups_per_row; // scales / biases count

    let mut packed_weight = vec![0u32; weight_u32_count];
    let mut scales_bf16 = vec![0u16; sb_count];
    let mut biases_bf16 = vec![0u16; sb_count];

    let quantize_row = |row: usize, w_out: &mut [u32], s_out: &mut [u16], b_out: &mut [u16]| {
        let row_base = row * in_dim;
        for g in 0..n_groups_per_row {
            let col_start = g * group_size;
            let col_end = (col_start + group_size).min(in_dim);
            let group_slice = &weights_f32[row_base + col_start..row_base + col_end];

            // Compute per-group affine parameters.
            let mut w_min = f32::INFINITY;
            let mut w_max = f32::NEG_INFINITY;
            for &w in group_slice {
                if w < w_min {
                    w_min = w;
                }
                if w > w_max {
                    w_max = w;
                }
            }
            if w_min == w_max {
                // Constant group — use a tiny non-zero range to avoid NaN.
                w_max = w_min + 1e-6;
            }
            let scale_f32 = (w_max - w_min) / max_q;
            let bias_f32 = w_min;

            let scale_bf16 = f32_to_bf16(scale_f32);
            let bias_bf16 = f32_to_bf16(bias_f32);
            s_out[g] = scale_bf16;
            b_out[g] = bias_bf16;

            // Quantize using the BF16-rounded scale and bias that MLX will
            // actually decode at runtime, avoiding systematic rounding drift.
            let scale = f32::from_bits((scale_bf16 as u32) << 16);
            let bias = f32::from_bits((bias_bf16 as u32) << 16);
            let inv_scale = if scale == 0.0 { 0.0 } else { 1.0 / scale };

            // Pack quantized values into uint32 words.
            let packed_col_start = col_start / pf;
            let u32_count_this_group = group_slice.len().div_ceil(pf);

            for u in 0..u32_count_this_group {
                let mut word: u32 = 0;
                let packed_col = packed_col_start + u;
                for b_bit in 0..pf {
                    let col_idx = col_start + u * pf + b_bit;
                    if col_idx >= col_end {
                        break;
                    }
                    let w = weights_f32[row_base + col_idx];
                    let q = ((w - bias) * inv_scale).round().clamp(0.0, max_q) as u32;
                    word |= q << (b_bit as u32 * bit_width);
                }
                if packed_col < packed_cols {
                    w_out[packed_col] = word;
                }
            }
        }
    };

    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(out_dim);
    if threads > 1 && out_dim >= 16 && packed_cols > 0 && n_groups_per_row > 0 {
        let rows_per_chunk = out_dim.div_ceil(threads);
        std::thread::scope(|scope| {
            let mut w_rest = packed_weight.as_mut_slice();
            let mut s_rest = scales_bf16.as_mut_slice();
            let mut b_rest = biases_bf16.as_mut_slice();
            let mut start_row = 0;
            while start_row < out_dim {
                let chunk_rows = rows_per_chunk.min(out_dim - start_row);
                let (w_chunk, w_tail) = w_rest.split_at_mut(chunk_rows * packed_cols);
                let (s_chunk, s_tail) = s_rest.split_at_mut(chunk_rows * n_groups_per_row);
                let (b_chunk, b_tail) = b_rest.split_at_mut(chunk_rows * n_groups_per_row);
                w_rest = w_tail;
                s_rest = s_tail;
                b_rest = b_tail;
                let base_row = start_row;
                scope.spawn(move || {
                    for local in 0..chunk_rows {
                        let w_row = &mut w_chunk[local * packed_cols..(local + 1) * packed_cols];
                        let s_row =
                            &mut s_chunk[local * n_groups_per_row..(local + 1) * n_groups_per_row];
                        let b_row =
                            &mut b_chunk[local * n_groups_per_row..(local + 1) * n_groups_per_row];
                        quantize_row(base_row + local, w_row, s_row, b_row);
                    }
                });
                start_row += chunk_rows;
            }
        });
    } else {
        for row in 0..out_dim {
            let w_row = &mut packed_weight[row * packed_cols..(row + 1) * packed_cols];
            let s_row = &mut scales_bf16[row * n_groups_per_row..(row + 1) * n_groups_per_row];
            let b_row = &mut biases_bf16[row * n_groups_per_row..(row + 1) * n_groups_per_row];
            quantize_row(row, w_row, s_row, b_row);
        }
    }

    // Validate that computed sizes match the layout descriptor.
    let weight_bytes = weight_u32_count * 4;
    if weight_bytes != weight_component.size {
        bail!(
            "Quantized weight byte count {weight_bytes} != layout expects {} \
             for `{weight_key}`",
            weight_component.size
        );
    }
    let scales_bytes = sb_count * 2;

    // Write weight, scales, biases contiguously at their layout offsets.
    file.seek(std::io::SeekFrom::Start(weight_file_offset))?;
    file.write_all(&u32_slice_to_bytes(&packed_weight))?;

    let scales_offset = weight_file_offset + weight_bytes as u64;
    file.seek(std::io::SeekFrom::Start(scales_offset))?;
    file.write_all(&u16_slice_to_bytes(&scales_bf16))?;

    let biases_offset = scales_offset + scales_bytes as u64;
    file.seek(std::io::SeekFrom::Start(biases_offset))?;
    file.write_all(&u16_slice_to_bytes(&biases_bf16))?;

    Ok(())
}
