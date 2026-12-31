//! Dtype helpers, shard resolution, output verification, and numeric conversions.

#[allow(unused_imports)]
use super::*;

// ─────────────────────────────────────────────────────────────────────────────
// Shard resolution helpers
// ─────────────────────────────────────────────────────────────────────────────

/// Collect the unique shard file names needed to pack a given layer.
///
/// Probes expert 0 (and expert 1 for large models where experts may span shard
/// boundaries) for each projection and suffix.
pub(super) fn dtype_nbytes(dtype: safetensors::Dtype) -> Result<usize> {
    use safetensors::Dtype;

    match dtype {
        Dtype::F32 | Dtype::U32 => Ok(4),
        Dtype::BF16 | Dtype::F16 => Ok(2),
        Dtype::U8 | Dtype::F8_E4M3 | Dtype::F8_E8M0 => Ok(1),
        other => bail!("Unsupported dtype {other:?} for expert packing"),
    }
}

/// Resolve the shard filename that contains tensor `key`.
///
/// Returns `None` if the key is absent from the index and no single-file model
/// exists.
pub(super) fn resolve_shard(
    key: &str,
    shard_map: &HashMap<String, String>,
    model_dir: &Path,
) -> Option<String> {
    if !shard_map.is_empty() {
        shard_map.get(key).cloned()
    } else {
        let single = model_dir.join("model.safetensors");
        if single.exists() {
            Some("model.safetensors".to_string())
        } else {
            None
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Detection helpers
// ─────────────────────────────────────────────────────────────────────────────

pub(super) fn collect_tensor_names(
    shard_map: &HashMap<String, String>,
    model_dir: &Path,
) -> Result<Vec<String>> {
    if !shard_map.is_empty() {
        return Ok(shard_map.keys().cloned().collect());
    }
    let single = model_dir.join("model.safetensors");
    if !single.exists() {
        bail!("Could not detect expert tensor layout: no safetensors index or single-file model");
    }
    let reader = ShardReader::open(&single)?;
    Ok(reader.tensors.keys().cloned().collect())
}

// ─────────────────────────────────────────────────────────────────────────────
// Verification
// ─────────────────────────────────────────────────────────────────────────────

/// Verify the output by checking file sizes and read-back sampling.
///
/// Checks:
/// 1. Every expected layer file exists with the correct byte count.
/// 2. The first 64 bytes of the gate_weight region in the first and last layers
///    are not all zero (guards against silent write failures).
/// 3. `layout.json` roundtrips through JSON without data loss.
pub(super) fn verify_output(layout: &ExpertPackLayout, output_dir: &Path) -> Result<()> {
    tracing::debug!(output_dir = %output_dir.display(), "Verifying packed experts");

    let expected_layer_bytes = (layout.expert_size * layout.num_experts) as u64;

    for &layer_idx in &layout.moe_layer_indices {
        let path = layout.layer_file_path(output_dir, layer_idx);
        let actual = fs::metadata(&path)
            .with_context(|| format!("Cannot stat {}", path.display()))?
            .len();
        if actual != expected_layer_bytes {
            bail!(
                "Verification failed: {} has {actual} bytes, expected {expected_layer_bytes}",
                path.display()
            );
        }
    }

    // Read-back sample from first and last MoE layers.
    let verify_layers: Vec<usize> = {
        let mut v = Vec::new();
        if let Some(&first) = layout.moe_layer_indices.first() {
            v.push(first);
        }
        if let Some(&last) = layout.moe_layer_indices.last() {
            if Some(last) != layout.moe_layer_indices.first().copied() {
                v.push(last);
            }
        }
        v
    };

    for layer_idx in verify_layers {
        let path = layout.layer_file_path(output_dir, layer_idx);
        let mut file = fs::File::open(&path)
            .with_context(|| format!("Readback open failed for {}", path.display()))?;
        let primary_comp = match layout.kind {
            ExpertPackKind::Plain => &layout.record.up_weight,
            ExpertPackKind::Gated => &layout.record.gate_weight,
        };
        let mut sample = [0u8; 64];
        let check_len = 64.min(primary_comp.size);

        for expert_idx in 0..layout.num_experts {
            let offset = (layout.expert_offset(expert_idx) + primary_comp.offset) as u64;
            file.seek(SeekFrom::Start(offset)).with_context(|| {
                format!(
                    "Seek failed for {} expert {expert_idx} at offset {offset}",
                    path.display()
                )
            })?;
            file.read_exact(&mut sample[..check_len]).with_context(|| {
                format!("Readback failed for {} expert {expert_idx}", path.display())
            })?;

            if sample[..check_len].iter().all(|&b| b == 0) {
                bail!(
                    "Verification failed: layer {layer_idx} expert {expert_idx} primary weight \
                     bytes are all zero — missing or corrupted expert tensor"
                );
            }
        }
    }

    tracing::debug!("Packed expert verification succeeded");

    // Roundtrip layout.json.
    let reloaded = ExpertPackLayout::load(output_dir).context("Failed to reload layout.json")?;
    if reloaded.expert_size != layout.expert_size
        || reloaded.num_experts != layout.num_experts
        || reloaded.moe_layer_indices != layout.moe_layer_indices
    {
        bail!("layout.json roundtrip mismatch — JSON serialization may be corrupted");
    }

    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
// Utility helpers
// ─────────────────────────────────────────────────────────────────────────────

/// Seek to `offset` and write `size` zero bytes.
pub(super) fn write_zeros(file: &mut fs::File, offset: u64, size: usize) -> Result<()> {
    file.seek(std::io::SeekFrom::Start(offset))?;
    file.write_all(&vec![0u8; size])?;
    Ok(())
}

/// Extract a required `usize` field from a JSON object.
pub(super) fn field_usize(obj: &serde_json::Value, key: &str) -> Result<usize> {
    obj.get(key)
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .ok_or_else(|| anyhow::anyhow!("config.json missing or invalid field `{key}`"))
}

/// Extract the first present `usize` field among `keys`.
pub(super) fn field_usize_any(obj: &serde_json::Value, keys: &[&str]) -> Result<usize> {
    for &k in keys {
        if let Some(v) = obj.get(k).and_then(|v| v.as_u64()) {
            return Ok(v as usize);
        }
    }
    bail!("config.json missing or invalid field (tried {:?})", keys)
}

/// Convert f32 to bf16 bit pattern with round-to-nearest-even.
#[inline]
pub(super) fn f32_to_bf16(v: f32) -> u16 {
    // bf16 = upper 16 bits of f32 (same exponent width, truncated mantissa).
    // Round-to-nearest-even: add 0x8000 (or 0x7FFF + lsb) before shifting.
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let round_bit = bits & 0xFFFF;
    let rounded = bits
        + if round_bit > 0x8000 || (round_bit == 0x8000 && lsb != 0) {
            0x8000
        } else {
            0
        };
    (rounded >> 16) as u16
}

/// Serialize `&[u32]` to little-endian bytes.
pub(super) fn u32_slice_to_bytes(src: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 4);
    for &v in src {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Serialize `&[u16]` to little-endian bytes.
pub(super) fn u16_slice_to_bytes(src: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 2);
    for &v in src {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Convert f32 to IEEE 754 f16 bit pattern (round-to-nearest-even) without external crate deps.
#[inline]
pub(super) fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7F_FFFF;

    if exp == 255 {
        // Inf or NaN.
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((mant >> 13) as u16)
        };
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7C00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let m = mant | 0x80_0000;
        let shift = (14 - half_exp) as u32;
        let half_mant = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        let rounded = if rem > halfway || (rem == halfway && (half_mant & 1) != 0) {
            half_mant + 1
        } else {
            half_mant
        };
        return sign | (rounded as u16);
    }
    let half_mant = mant >> 13;
    let rem = mant & 0x1FFF;
    let rounded = if rem > 0x1000 || (rem == 0x1000 && (half_mant & 1) != 0) {
        (half_exp as u16) << 10 | (half_mant as u16)
    } else {
        return sign | ((half_exp as u16) << 10) | (half_mant as u16);
    };
    sign | rounded.wrapping_add(1)
}

/// Convert IEEE 754 f16 bit pattern to f32 without external crate dependency.
#[inline]
pub(super) fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x3FF) as u32;

    if exp == 0 {
        if mant == 0 {
            // Signed zero.
            f32::from_bits(sign << 31)
        } else {
            // Subnormal f16 → normalized f32.
            let mut m = mant;
            let mut e = 0i32;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            let f32_exp = (127 - 15 + 1 + e) as u32;
            f32::from_bits((sign << 31) | (f32_exp << 23) | (m << 13))
        }
    } else if exp == 31 {
        // Infinity or NaN.
        f32::from_bits((sign << 31) | (0xFF << 23) | (mant << 13))
    } else {
        // Normal f16.
        let f32_exp = exp + 127 - 15;
        f32::from_bits((sign << 31) | (f32_exp << 23) | (mant << 13))
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────
