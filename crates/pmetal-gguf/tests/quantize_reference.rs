//! Bit-exact quantization checks against the reference quantizers.
//!
//! `fixtures/quantize_reference.blocks` holds, for each format whose reference
//! quantizer is simple enough to be reproduced exactly, an input tensor and the
//! bytes the reference produces for it. The input includes the cases that
//! stress the rounding rules: an all-zero block, a constant block, a block
//! dominated by one outlier, and values that are exact halves.
//!
//! Fixture layout (little endian): `u32 entries`, then per entry
//! `u32 ggml_type, u32 n_values, u32 n_bytes`, the `f32` input and the
//! expected bytes.

use pmetal_gguf::{GgmlType, quantize};

const FIXTURE: &[u8] = include_bytes!("fixtures/quantize_reference.blocks");

fn u32_at(pos: &mut usize) -> u32 {
    let v = u32::from_le_bytes(FIXTURE[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    v
}

fn check(dtype: GgmlType) {
    let mut pos = 0;
    let entries = u32_at(&mut pos);
    for _ in 0..entries {
        let ty = u32_at(&mut pos);
        let n_values = u32_at(&mut pos) as usize;
        let n_bytes = u32_at(&mut pos) as usize;
        let input: Vec<f32> = FIXTURE[pos..pos + 4 * n_values]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        pos += 4 * n_values;
        let expected = &FIXTURE[pos..pos + n_bytes];
        pos += n_bytes;
        if GgmlType::try_from(ty).unwrap() != dtype {
            continue;
        }

        // As one row and as rows of 256: blocks are independent of how the
        // tensor is cut into rows.
        for n_per_row in [n_values, 256] {
            let got = quantize::quantize_tensor(&input, dtype, n_per_row, None).unwrap();
            assert_eq!(got.len(), expected.len());
            let block = dtype.type_size();
            if let Some(i) = (0..got.len()).find(|&i| got[i] != expected[i]) {
                panic!(
                    "{dtype:?}: first differing byte {i} (block {}, offset {} of {block}): got {:#04x}, reference {:#04x}; {} bytes differ",
                    i / block,
                    i % block,
                    got[i],
                    expected[i],
                    got.iter().zip(expected).filter(|(a, b)| a != b).count()
                );
            }
        }
        return;
    }
    panic!("no fixture for {dtype:?}");
}

macro_rules! reference_tests {
    ($($name:ident => $ty:expr),* $(,)?) => {
        $(#[test] fn $name() { check($ty); })*
    };
}

reference_tests! {
    q4_0 => GgmlType::Q4_0,
    q4_1 => GgmlType::Q4_1,
    q5_0 => GgmlType::Q5_0,
    q5_1 => GgmlType::Q5_1,
    q8_0 => GgmlType::Q8_0,
    tq1_0 => GgmlType::Tq1_0,
    tq2_0 => GgmlType::Tq2_0,
    mxfp4 => GgmlType::Mxfp4,
}

#[test]
fn remaining_formats_hold_block_invariants_and_round_trip_bounds() {
    use pmetal_gguf::dequant::dequantize;

    let n = 512usize;
    let signal: Vec<f32> = (0..n).map(|i| 0.1 + 2.0 * (i as f32).cos()).collect();
    let zeros = vec![0.0f32; n];

    let formats: &[(GgmlType, f32)] = &[
        (GgmlType::Q2K, 0.025),
        (GgmlType::Q3K, 0.015),
        (GgmlType::Q4K, 0.008),
        (GgmlType::Q5K, 0.004),
        (GgmlType::Q6K, 0.002),
        (GgmlType::Q8K, 0.001),
        (GgmlType::Iq4Nl, 0.008),
        (GgmlType::Iq4Xs, 0.008),
        (GgmlType::Nvfp4, 0.01),
        (GgmlType::Q1_0, 0.05),
    ];

    for &(dtype, max_err) in formats {
        // Row-cut invariance: cutting a 512-element tensor into 1x512 or 2x256 produces the exact same bytes.
        let single_row = quantize::quantize_tensor(&signal, dtype, n, None).unwrap();
        let two_rows = quantize::quantize_tensor(&signal, dtype, 256, None).unwrap();
        assert_eq!(single_row.len(), dtype.tensor_size(n), "{dtype:?}");
        assert_eq!(single_row, two_rows, "{dtype:?}: row cut altered bytes");

        // Round-trip error stays within bound on decoded finite floats.
        let back = dequantize(&single_row, dtype, &[n as i32]).unwrap();
        assert_eq!(back.len(), n);
        assert!(back.iter().all(|v| v.is_finite()), "{dtype:?}");
        let err = (signal
            .iter()
            .zip(&back)
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum::<f64>()
            .sqrt()
            / n as f64) as f32;
        assert!(err < max_err, "{dtype:?}: err={err} >= {max_err}");

        // Zero block invariant: all-zero input dequantizes back to exact zero.
        let zero_bytes = quantize::quantize_tensor(&zeros, dtype, 256, None).unwrap();
        let zero_back = dequantize(&zero_bytes, dtype, &[n as i32]).unwrap();
        assert!(
            zero_back.iter().all(|&v| v == 0.0),
            "{dtype:?}: zero input produced non-zero reconstruction"
        );
    }
}
