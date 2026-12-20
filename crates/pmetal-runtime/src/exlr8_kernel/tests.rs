use super::*;
use crate::InlineArray;
use crate::compat::Dtype;

fn synthetic_weights(rows: usize, cols: usize) -> Vec<f32> {
    (0..rows * cols)
        .map(|i| {
            let t = (i as f32) * 0.23 + 0.11;
            t.sin() * (0.4 + (i % 11) as f32 * 0.08) + ((i % 5) as f32 - 2.0) * 0.13
        })
        .collect()
}

#[test]
fn v2_and_v4_viterbi_quantize_and_metal_dequant_gemv_match_cpu_f64() {
    for version in [Exlr8Version::V2, Exlr8Version::V4] {
        let rows = 12usize;
        let cols = 64usize;
        let group_size = 32usize;
        let cb = default_codebook(version);
        let weights = synthetic_weights(rows, cols);

        let (packed, scales) =
            exlr8_quantize_cpu(version, &weights, rows, cols, group_size, &cb).expect("quantize");

        let cb_f64: Vec<f64> = cb.iter().map(|&v| f64::from(v)).collect();
        let scales_f64: Vec<f64> = scales.iter().map(|&v| f64::from(v)).collect();
        let ref_w = exlr8_dequant_cpu_f64(
            version,
            &packed,
            &scales_f64,
            &cb_f64,
            rows,
            cols,
            group_size,
        )
        .expect("cpu dequant");

        // Quantization reconstruction error should stay well-bounded, and v4 < v2.
        let mse: f64 = weights
            .iter()
            .zip(ref_w.iter())
            .map(|(&a, &b)| {
                let d = f64::from(a) - b;
                d * d
            })
            .sum::<f64>()
            / (weights.len() as f64);
        let rmse = mse.sqrt();
        let max_rmse = match version {
            Exlr8Version::V2 => 0.25,
            Exlr8Version::V4 => 0.08,
        };
        assert!(
            rmse < max_rmse,
            "v{} Viterbi RMSE too high: {rmse} >= {max_rmse}",
            version.as_u8()
        );

        let words_per_row = version.expected_words_per_row(cols).unwrap() as i32;
        let groups_per_row = (cols / group_size) as i32;
        let p_arr = InlineArray::from_u32_slice(&packed, &[rows as i32, words_per_row]);
        let s_arr = InlineArray::from_f32_slice(&scales, &[rows as i32, groups_per_row]);
        let c_arr = InlineArray::from_f32_slice(&cb, &[cb.len() as i32]);

        let mut gpu_w = exlr8_dequant(
            version,
            &p_arr,
            &s_arr,
            &c_arr,
            group_size as i32,
            Dtype::Float32,
        )
        .expect("metal dequant");
        let gpu_w_vals = gpu_w.to_f32_vec(rows * cols).expect("eval gpu_w");
        for (i, (&got, &want)) in gpu_w_vals.iter().zip(ref_w.iter()).enumerate() {
            assert!(
                (f64::from(got) - want).abs() < 1e-5,
                "v{} dequant mismatch at {i}: got={got}, want={want}",
                version.as_u8()
            );
        }

        let m = 3usize;
        let x_data = synthetic_weights(m, cols);
        let x_f64: Vec<f64> = x_data.iter().map(|&v| f64::from(v)).collect();
        let ref_y = exlr8_gemv_cpu_f64(
            version,
            &x_f64,
            m,
            &packed,
            &scales_f64,
            &cb_f64,
            rows,
            cols,
            group_size,
        )
        .expect("cpu gemv");
        let x_arr = InlineArray::from_f32_slice(&x_data, &[m as i32, cols as i32]);
        let mut gpu_y = exlr8_gemv(
            version,
            &x_arr,
            &p_arr,
            &s_arr,
            &c_arr,
            group_size as i32,
            Dtype::Float32,
        )
        .expect("metal gemv");
        let gpu_y_vals = gpu_y.to_f32_vec(m * rows).expect("eval gpu_y");
        for (i, (&got, &want)) in gpu_y_vals.iter().zip(ref_y.iter()).enumerate() {
            assert!(
                (f64::from(got) - want).abs() < 1e-4,
                "v{} gemv mismatch at {i}: got={got}, want={want}",
                version.as_u8()
            );
        }
    }
}

#[test]
fn exlr8_rejects_invalid_versions_shapes_and_group_sizes() {
    assert!(Exlr8Version::from_u8(1).is_err());
    assert!(Exlr8Version::from_u8(3).is_err());
    assert!(Exlr8Version::from_u8(5).is_err());
    assert!(Exlr8Version::parse_tag("v3").is_err());

    let cb_v2 = default_codebook_v2();
    let packed = InlineArray::from_u32_slice(&[0u32; 4], &[2, 2]);
    let scales = InlineArray::from_f32_slice(&[1.0f32; 2], &[2, 1]);
    let cb_arr = InlineArray::from_f32_slice(&cb_v2, &[64]);

    // Group size not multiple of 16.
    assert!(
        exlr8_dequant(
            Exlr8Version::V2,
            &packed,
            &scales,
            &cb_arr,
            12,
            Dtype::Float32
        )
        .is_err()
    );
    // Wrong codebook length for v4.
    assert!(
        exlr8_dequant(
            Exlr8Version::V4,
            &packed,
            &scales,
            &cb_arr,
            16,
            Dtype::Float32
        )
        .is_err()
    );
    // Odd u32 word count for v4.
    let odd_packed = InlineArray::from_u32_slice(&[0u32; 3], &[1, 3]);
    let cb_v4 = InlineArray::from_f32_slice(&default_codebook_v4(), &[256]);
    let odd_scales = InlineArray::from_f32_slice(&[1.0f32], &[1, 1]);
    assert!(
        exlr8_dequant(
            Exlr8Version::V4,
            &odd_packed,
            &odd_scales,
            &cb_v4,
            16,
            Dtype::Float32
        )
        .is_err()
    );
}

#[test]
fn exlr8_sha256_digest_is_deterministic_and_sensitive() {
    let d1 = exlr8_payload_sha256(Exlr8Version::V2, 4, 32, 32, &[1, 2], &[3, 4], &[5, 6], None);
    let d2 = exlr8_payload_sha256(Exlr8Version::V2, 4, 32, 32, &[1, 2], &[3, 4], &[5, 6], None);
    let d3 = exlr8_payload_sha256(Exlr8Version::V4, 4, 32, 32, &[1, 2], &[3, 4], &[5, 6], None);
    let d4 = exlr8_payload_sha256(Exlr8Version::V2, 4, 32, 32, &[1, 3], &[3, 4], &[5, 6], None);
    assert_eq!(d1.len(), 64);
    assert_eq!(d1, d2);
    assert_ne!(d1, d3);
    assert_ne!(d1, d4);
}
