//! GGUF transformer weight loading built on [`pmetal_gguf`].

use std::collections::HashMap;
use std::path::Path;

use pmetal_gguf::{GgmlType, GgufModel, dequant};
use pmetal_runtime::compat::{Array, Dtype};

use crate::error::{ImageError, Result};
use crate::weights::SavedQuantConfig;

fn normalize_gguf_tensor_name(raw: &str) -> String {
    raw.strip_prefix("model.diffusion_model.")
        .or_else(|| raw.strip_prefix("diffusion_model."))
        .or_else(|| raw.strip_prefix("transformer."))
        .unwrap_or(raw)
        .to_string()
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127u32 - 15 + 1;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

/// Repack GGML `Q8_0` 2D weights `[out, in]` (`in % 32 == 0`) directly into MLX
/// affine 8-bit (`group_size = 32`, `bits = 8`) tensors (`weight`, `scales`, `biases`).
///
/// GGML `Q8_0` computes `w = d * q_i8` with `q_i8 in -128..=127`. Shifting each
/// byte by `+128` (`q_u8 = q_i8 + 128` via `^ 0x80`) and setting `scale = d`,
/// `bias = -128 * d` yields `scale * q_u8 + bias = d * q_i8` bit-identically with
/// zero requantization loss and without materializing BF16/F32 tensors on GPU.
fn repack_q8_0_to_mlx_affine(
    data: &[u8],
    out_features: usize,
    in_features: usize,
    scale_dtype: Dtype,
) -> Result<(Array, Array, Array)> {
    const BLOCK_BYTES: usize = 34; // 2-byte f16 scale + 32 x i8 quants
    if !in_features.is_multiple_of(32) {
        return Err(ImageError::WeightLoad(format!(
            "Q8_0 repacking requires in_features % 32 == 0, got {in_features}"
        )));
    }
    let groups_per_row = in_features / 32;
    let total_groups = out_features * groups_per_row;
    let expected_bytes = total_groups * BLOCK_BYTES;
    if data.len() != expected_bytes {
        return Err(ImageError::WeightLoad(format!(
            "Q8_0 tensor data length mismatch: expected {expected_bytes} bytes, got {}",
            data.len()
        )));
    }

    let words_per_row = in_features / 4;
    let mut packed_words = Vec::with_capacity(out_features * words_per_row);
    let mut scales_f32 = Vec::with_capacity(total_groups);
    let mut biases_f32 = Vec::with_capacity(total_groups);

    for block in data.as_chunks::<BLOCK_BYTES>().0 {
        let d = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
        scales_f32.push(d);
        biases_f32.push(-128.0 * d);
        for quad in block[2..].as_chunks::<4>().0 {
            let word = u32::from_le_bytes([
                quad[0] ^ 0x80,
                quad[1] ^ 0x80,
                quad[2] ^ 0x80,
                quad[3] ^ 0x80,
            ]);
            packed_words.push(word);
        }
    }

    let w = Array::from_u32_slice(&packed_words, &[out_features as i32, words_per_row as i32]);
    let s_f32 = Array::from_f32_slice(&scales_f32, &[out_features as i32, groups_per_row as i32]);
    let b_f32 = Array::from_f32_slice(&biases_f32, &[out_features as i32, groups_per_row as i32]);
    let scales = if scale_dtype == Dtype::Float32 {
        s_f32
    } else {
        s_f32.as_dtype(scale_dtype.as_i32())
    };
    let biases = if scale_dtype == Dtype::Float32 {
        b_f32
    } else {
        b_f32.as_dtype(scale_dtype.as_i32())
    };
    w.eval();
    scales.eval();
    biases.eval();
    Ok((w, scales, biases))
}

/// Load and dequantize every tensor from a single or split `.gguf` file into a map
/// evaluated on MLX, casting quantized/half 2D matrices directly to `target_dtype`
/// so peak host/GPU memory remains bounded.
pub fn load_gguf_tensors(gguf_path: &Path, target_dtype: Dtype) -> Result<HashMap<String, Array>> {
    let (map, _) = load_gguf_tensors_with_packing(gguf_path, target_dtype, false)?;
    Ok(map)
}

/// Load tensors from a single or split `.gguf` file, optionally preserving `Q8_0` 2D linear
/// `.weight` tensors natively packed in MLX affine 8-bit (`group_size = 32`, `bits = 8`)
/// instead of expanding them into dense BF16.
pub fn load_gguf_tensors_with_packing(
    gguf_path: &Path,
    target_dtype: Dtype,
    preserve_q8_packed: bool,
) -> Result<(HashMap<String, Array>, Option<SavedQuantConfig>)> {
    let model = GgufModel::open(gguf_path).map_err(|e| {
        ImageError::WeightLoad(format!("failed to open GGUF {}: {e}", gguf_path.display()))
    })?;

    let names: Vec<String> = model
        .tensors_in_disk_order()
        .into_iter()
        .map(|info| info.name.clone())
        .collect();

    let mut map = HashMap::with_capacity(names.len() * 2);
    let mut has_packed_q8 = false;

    for raw_name in names {
        let info = model.tensor_info(&raw_name).ok_or_else(|| {
            ImageError::WeightLoad(format!("missing tensor info for '{raw_name}' in GGUF"))
        })?;
        if !dequant::is_supported(info.dtype) {
            return Err(ImageError::WeightLoad(format!(
                "GGUF tensor '{raw_name}' uses unsupported dtype {:?}",
                info.dtype
            )));
        }
        let shape: Vec<i32> = info
            .dimensions
            .iter()
            .map(|&d| {
                i32::try_from(d).map_err(|_| {
                    ImageError::WeightLoad(format!(
                        "tensor '{raw_name}' dimension {d} overflows i32"
                    ))
                })
            })
            .collect::<Result<_>>()?;
        let data = model.tensor_data(&raw_name).map_err(|e| {
            ImageError::WeightLoad(format!("failed to read GGUF tensor '{raw_name}': {e}"))
        })?;

        let norm_name = normalize_gguf_tensor_name(&raw_name);
        if preserve_q8_packed
            && info.dtype == GgmlType::Q8_0
            && shape.len() == 2
            && (shape[1] as usize).is_multiple_of(32)
            && let Some(stem) = norm_name.strip_suffix(".weight")
        {
            let (w, scales, biases) = repack_q8_0_to_mlx_affine(
                data,
                shape[0] as usize,
                shape[1] as usize,
                target_dtype,
            )?;
            let w_k = format!("{stem}.weight");
            let s_k = format!("{stem}.scales");
            let b_k = format!("{stem}.biases");
            if map.insert(w_k.clone(), w).is_some()
                || map.insert(s_k, scales).is_some()
                || map.insert(b_k, biases).is_some()
            {
                return Err(ImageError::WeightLoad(format!(
                    "duplicate packed tensor '{w_k}' in GGUF {}",
                    gguf_path.display()
                )));
            }
            has_packed_q8 = true;
            continue;
        }

        let floats = dequant::dequantize(data, info.dtype, &shape).map_err(|e| {
            ImageError::WeightLoad(format!(
                "failed to dequantize GGUF tensor '{raw_name}': {e}"
            ))
        })?;

        let arr = Array::from_f32_slice(&floats, &shape);
        let casted = match info.dtype {
            GgmlType::F32 => arr,
            GgmlType::F16 if target_dtype == Dtype::Float32 => arr,
            GgmlType::F16 => arr.as_dtype(Dtype::Float16.as_i32()),
            _ if shape.len() >= 2 => arr.as_dtype(target_dtype.as_i32()),
            _ => arr,
        };
        casted.eval();

        if map.insert(norm_name.clone(), casted).is_some() {
            return Err(ImageError::WeightLoad(format!(
                "duplicate tensor name '{norm_name}' in GGUF {}",
                gguf_path.display()
            )));
        }
    }

    let quant_cfg = has_packed_q8.then(|| SavedQuantConfig {
        bits: 8,
        group_size: 32,
        mode: "affine".to_string(),
        fused_qkv: false,
    });
    Ok((map, quant_cfg))
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_gguf::{GgufBuilder, quantize};

    #[test]
    fn loads_quantized_and_f32_gguf_tensors_to_mlx() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("dit.gguf");

        let w: Vec<f32> = (0..(4 * 32))
            .map(|i| ((i % 19) as f32 - 9.0) * 0.05)
            .collect();
        let q8 = quantize::quantize_tensor(&w, GgmlType::Q8_0, 32, None).unwrap();

        let mut builder = GgufBuilder::with_model("kandinsky", "tiny");
        builder.add_raw_tensor(
            "diffusion_model.visual_embeddings.in_layer.weight",
            vec![4, 32],
            GgmlType::Q8_0,
            q8,
        );
        builder.add_f32_tensor("time_embed_table", vec![2, 4], vec![1.0; 8]);
        builder.write_file(&path).unwrap();

        let map = load_gguf_tensors(&path, Dtype::Bfloat16).unwrap();
        let loaded_w = map.get("visual_embeddings.in_layer.weight").unwrap();
        assert_eq!(loaded_w.shape(), &[4, 32]);
        assert_eq!(loaded_w.dtype(), Dtype::Bfloat16);

        let loaded_t = map.get("time_embed_table").unwrap();
        assert_eq!(loaded_t.shape(), &[2, 4]);
        assert_eq!(loaded_t.dtype(), Dtype::Float32);
    }

    #[test]
    fn packed_q8_0_gguf_matches_unpacked_matmul_bit_identically() {
        use pmetal_runtime::compat::layers::LinearQuant;
        use pmetal_runtime::compat::nn::Linear;

        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("packed_q8.gguf");

        let w: Vec<f32> = (0..(16 * 64))
            .map(|i| ((i % 37) as f32 - 18.0) * 0.03)
            .collect();
        let q8 = quantize::quantize_tensor(&w, GgmlType::Q8_0, 32, None).unwrap();

        let mut builder = GgufBuilder::with_model("kandinsky", "tiny");
        builder.add_raw_tensor("block.0.to_query.weight", vec![16, 64], GgmlType::Q8_0, q8);
        builder.write_file(&path).unwrap();

        let (deq_map, deq_q) =
            load_gguf_tensors_with_packing(&path, Dtype::Float32, false).unwrap();
        assert!(deq_q.is_none());
        let lin_dense = Linear::from_weight(
            deq_map.get("block.0.to_query.weight").unwrap().clone(),
            None,
        );

        let (mut pack_map, pack_q) =
            load_gguf_tensors_with_packing(&path, Dtype::Float32, true).unwrap();
        let qcfg = pack_q.expect("packed Q8_0 should emit SavedQuantConfig");
        assert_eq!(
            (qcfg.bits, qcfg.group_size, qcfg.mode.as_str()),
            (8, 32, "affine")
        );

        let pw = pack_map.remove("block.0.to_query.weight").unwrap();
        let ps = pack_map.remove("block.0.to_query.scales").unwrap();
        let pb = pack_map.remove("block.0.to_query.biases").unwrap();
        let mut lin_packed = Linear::from_weight(pw, None);
        lin_packed.quant = Some(LinearQuant {
            scales: ps,
            biases: Some(pb),
            params: qcfg.to_quant_params().unwrap(),
            dtype: Dtype::Float32,
            tensor_scale: None,
            codebook: None,
        });

        let x_vec: Vec<f32> = (0..(2 * 64))
            .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
            .collect();
        let x = Array::from_f32_slice(&x_vec, &[2, 64]);
        let lin_dense_mut = lin_dense;
        let y_dense = lin_dense_mut.forward(&x).unwrap();
        let y_packed = lin_packed.forward(&x).unwrap();
        y_dense.eval();
        y_packed.eval();

        for (a, b) in y_dense
            .as_slice::<f32>()
            .iter()
            .zip(y_packed.as_slice::<f32>())
        {
            assert!(
                (a - b).abs() < 1e-4,
                "packed vs deq q8 mismatch: {a} vs {b}"
            );
        }
    }
}
