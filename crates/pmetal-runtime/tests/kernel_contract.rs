//! 5-Gate Planted-Control Kernel Contract verification harness.
//!
//! Enforces the contract documented in `docs/kernel-contract.md` against real
//! `pmetal-runtime` ops (`hadamard_transform` and `Rotary` inverse frequencies):
//! 1. Finiteness (no NaN / Inf)
//! 2. Reference parity against an independent FP64 host implementation
//! 3. Shape & stride edge cases (non-contiguous transpose, multi-batch, invalid errors)
//! 4. Determinism (0 ULPs across repeated runs)
//! 5. Planted-fault sensitivity (proves the harness catches NaN, sign flip,
//!    off-by-one stride, and stale additive bias)

use pmetal_runtime::InlineArray;
use pmetal_runtime::compat::Dtype;
use pmetal_runtime::exlr8_kernel::{
    Exlr8Version, default_codebook, exlr8_dequant, exlr8_dequant_cpu_f64, exlr8_gemv,
    exlr8_gemv_cpu_f64, exlr8_matmul, exlr8_quantize_cpu,
};
use pmetal_runtime::hadamard::hadamard_transform;
use pmetal_runtime::rope::Rotary;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GateFailure {
    NonFinite { index: usize },
    ParityMismatch { index: usize, abs_err: u64 },
}

/// Evaluates Gates 1 (finiteness) and 2 (FP64 reference parity) without NaN blind spots.
fn check_gates_1_and_2(
    actual: &[f32],
    reference_f64: &[f64],
    atol: f64,
    rtol: f64,
) -> Result<(), GateFailure> {
    assert_eq!(actual.len(), reference_f64.len(), "output length mismatch");
    for (i, (&a, &r)) in actual.iter().zip(reference_f64.iter()).enumerate() {
        // Gate 1: explicit finiteness check (rejects NaN, +Inf, -Inf).
        if !a.is_finite() || !r.is_finite() {
            return Err(GateFailure::NonFinite { index: i });
        }
        // Gate 2: tolerance check written positively so NaN could never slip through.
        let diff = (f64::from(a) - r).abs();
        let limit = atol + rtol * r.abs();
        if !diff.is_finite() || diff > limit {
            return Err(GateFailure::ParityMismatch {
                index: i,
                abs_err: diff.to_bits(),
            });
        }
    }
    Ok(())
}

/// Independent FP64 normalized block-diagonal Walsh-Hadamard transform reference.
fn fwht_reference_f64(input: &[f32], block_size: usize) -> Vec<f64> {
    assert_eq!(input.len() % block_size, 0);
    let mut out: Vec<f64> = input.iter().map(|&v| f64::from(v)).collect();
    let inv_sqrt_b = 1.0 / (block_size as f64).sqrt();
    for chunk in out.chunks_mut(block_size) {
        let mut stride = 1usize;
        while stride < block_size {
            for base in (0..block_size).step_by(stride * 2) {
                for j in 0..stride {
                    let u = chunk[base + j];
                    let v = chunk[base + j + stride];
                    chunk[base + j] = u + v;
                    chunk[base + j + stride] = u - v;
                }
            }
            stride *= 2;
        }
        for val in chunk.iter_mut() {
            *val *= inv_sqrt_b;
        }
    }
    out
}

/// Deterministic asymmetric non-zero test vector so sign/stride/bias faults cannot hide.
fn asymmetric_vector(len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let phase = (i as f32) * 0.37 + 0.19;
            phase.sin() * (1.0 + (i % 7) as f32 * 0.23) + (i as f32) * 0.013
        })
        .collect()
}

#[test]
fn gate_1_to_4_fwht_kernel_contract() {
    for &block_size in &[32i32, 64, 128] {
        let rows = 3usize;
        let len = rows * (block_size as usize);
        let data = asymmetric_vector(len);
        let expected = fwht_reference_f64(&data, block_size as usize);

        let x = InlineArray::from_f32_slice(&data, &[rows as i32, block_size]);
        let mut y1 = hadamard_transform(&x, block_size).expect("fwht run 1");
        let y1_vals = y1.to_f32_vec(len).expect("eval y1");

        // Gates 1 & 2: finiteness and FP64 parity.
        check_gates_1_and_2(&y1_vals, &expected, 1e-4, 1e-4)
            .unwrap_or_else(|f| panic!("block_size={block_size} failed: {f:?}"));

        // Gate 4: bit-exact determinism across repeated runs (0 ULPs).
        let mut y2 = hadamard_transform(&x, block_size).expect("fwht run 2");
        let y2_vals = y2.to_f32_vec(len).expect("eval y2");
        for (i, (a, b)) in y1_vals.iter().zip(y2_vals.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "non-determinism at block_size={block_size}, index={i}"
            );
        }

        // Self-inverse orthogonality check: H(H(x)) == x.
        let mut rt = hadamard_transform(&y1, block_size).expect("fwht inverse");
        let rt_vals = rt.to_f32_vec(len).expect("eval rt");
        let orig_f64: Vec<f64> = data.iter().map(|&v| f64::from(v)).collect();
        check_gates_1_and_2(&rt_vals, &orig_f64, 1e-4, 1e-4)
            .unwrap_or_else(|f| panic!("round-trip block_size={block_size} failed: {f:?}"));
    }
}

#[test]
fn gate_3_fwht_shape_stride_and_error_edges() {
    // Non-contiguous transposed 2D input must match contiguous reference.
    let cols = 32usize;
    let rows = 5usize;
    let base = asymmetric_vector(cols * rows);
    let t = InlineArray::from_f32_slice(&base, &[cols as i32, rows as i32]);
    let transposed = t.transpose_axes(&[1, 0]);
    // Compute expected host transpose first.
    let mut host_t = vec![0.0f32; rows * cols];
    for c in 0..cols {
        for r in 0..rows {
            host_t[r * cols + c] = base[c * rows + r];
        }
    }
    let expected = fwht_reference_f64(&host_t, 32);
    let mut y = hadamard_transform(&transposed, 32).expect("non-contiguous transpose fwht");
    let got = y.to_f32_vec(rows * cols).expect("eval transposed fwht");
    check_gates_1_and_2(&got, &expected, 1e-4, 1e-4).expect("transposed parity");

    // Empty valid tensor preserves shape without crashing.
    let empty = InlineArray::zeros(&[0, 32], Dtype::Float32.as_i32());
    let empty_out = hadamard_transform(&empty, 32).expect("empty fwht");
    assert_eq!(empty_out.shape(), &[0, 32]);

    // Invalid block sizes / misaligned widths must return Err.
    let valid_32 = InlineArray::from_f32_slice(&asymmetric_vector(32), &[1, 32]);
    assert!(hadamard_transform(&valid_32, 16).is_err());
    assert!(hadamard_transform(&valid_32, 48).is_err());
    let misaligned = InlineArray::from_f32_slice(&asymmetric_vector(30), &[1, 30]);
    assert!(hadamard_transform(&misaligned, 32).is_err());
}

#[test]
fn gate_5_planted_fault_sensitivity_all_four_controls() {
    let data = asymmetric_vector(64);
    let reference = fwht_reference_f64(&data, 64);
    let x = InlineArray::from_f32_slice(&data, &[1, 64]);
    let mut y = hadamard_transform(&x, 64).expect("baseline fwht");
    let clean = y.to_f32_vec(64).expect("eval baseline");

    // Sanity: clean output passes Gates 1 & 2.
    assert!(check_gates_1_and_2(&clean, &reference, 1e-4, 1e-4).is_ok());

    // Planted Fault A: injected NaN MUST trip Gate 1.
    let mut with_nan = clean.clone();
    with_nan[17] = f32::NAN;
    assert!(matches!(
        check_gates_1_and_2(&with_nan, &reference, 1e-4, 1e-4),
        Err(GateFailure::NonFinite { index: 17 })
    ));

    // Planted Fault B: sign flip (-y) MUST trip Gate 2.
    let flipped: Vec<f32> = clean.iter().map(|&v| -v).collect();
    assert!(matches!(
        check_gates_1_and_2(&flipped, &reference, 1e-4, 1e-4),
        Err(GateFailure::ParityMismatch { .. })
    ));

    // Planted Fault C: off-by-one stride / cyclic shift MUST trip Gate 2.
    let mut shifted = clean.clone();
    shifted.rotate_left(1);
    assert!(matches!(
        check_gates_1_and_2(&shifted, &reference, 1e-4, 1e-4),
        Err(GateFailure::ParityMismatch { .. })
    ));

    // Planted Fault D: stale additive bias MUST trip Gate 2.
    let biased: Vec<f32> = clean.iter().map(|&v| v + 0.05).collect();
    assert!(matches!(
        check_gates_1_and_2(&biased, &reference, 1e-4, 1e-4),
        Err(GateFailure::ParityMismatch { .. })
    ));
}

#[test]
fn rope_inverse_frequencies_satisfy_contract() {
    let head_dim = 64i32;
    let theta = 10_000.0f64;
    let rotary = Rotary::plain(head_dim, head_dim, theta);
    let freqs = rotary.inverse_frequencies(2048);

    // Independent FP64 reference: inv_freq[i] = theta^(-2i / head_dim).
    let expected: Vec<f64> = (0..(head_dim as usize / 2))
        .map(|i| theta.powf(-2.0 * (i as f64) / f64::from(head_dim)))
        .collect();
    check_gates_1_and_2(&freqs, &expected, 1e-6, 1e-5).expect("rope inv_freq parity");

    // Gate 4: determinism.
    assert_eq!(freqs, rotary.inverse_frequencies(2048));
}

// ============================================================================
// EXLR8 v2 / v4 Trellis Quantization — 5-Gate Planted-Control Kernel Contract
// ============================================================================

/// Helper constructing quantized EXLR8 v2/v4 device tensors alongside their exact
/// host inputs so every gate validates against the independent FP64 host reference.
struct Exlr8Fixture {
    packed_host: Vec<u32>,
    scales_f64: Vec<f64>,
    codebook_f64: Vec<f64>,
    packed_dev: InlineArray,
    scales_dev: InlineArray,
    codebook_dev: InlineArray,
}

impl Exlr8Fixture {
    fn build(version: Exlr8Version, rows: usize, in_features: usize, group_size: usize) -> Self {
        let cb_f32 = default_codebook(version);
        let weights = asymmetric_vector(rows * in_features);
        let (packed_host, scales_f32) =
            exlr8_quantize_cpu(version, &weights, rows, in_features, group_size, &cb_f32)
                .expect("viterbi quantize fixture");
        let words_per_row = version
            .expected_words_per_row(in_features)
            .expect("words_per_row") as i32;
        let groups_per_row = (in_features / group_size) as i32;
        let packed_dev = InlineArray::from_u32_slice(&packed_host, &[rows as i32, words_per_row]);
        let scales_dev = InlineArray::from_f32_slice(&scales_f32, &[rows as i32, groups_per_row]);
        let codebook_dev = InlineArray::from_f32_slice(&cb_f32, &[cb_f32.len() as i32]);
        Self {
            packed_host,
            scales_f64: scales_f32.into_iter().map(f64::from).collect(),
            codebook_f64: cb_f32.into_iter().map(f64::from).collect(),
            packed_dev,
            scales_dev,
            codebook_dev,
        }
    }
}

#[test]
fn gate_1_to_4_exlr8_v2_and_v4_dequant_and_gemv_contract() {
    // Cover non-multiple-of-4 row counts, multi-stride SIMD tile loops (576 = 36 tiles > 32),
    // and multiple group sizes across both v2 (2-bit) and v4 (4-bit) trellis formats.
    let cases = [
        (Exlr8Version::V2, 7usize, 64usize, 16usize, 1usize),
        (Exlr8Version::V2, 13, 576, 64, 5),
        (Exlr8Version::V4, 7, 64, 32, 1),
        (Exlr8Version::V4, 15, 576, 64, 4),
    ];

    for (version, rows, in_features, group_size, m) in cases {
        let fx = Exlr8Fixture::build(version, rows, in_features, group_size);
        let expected_w = exlr8_dequant_cpu_f64(
            version,
            &fx.packed_host,
            &fx.scales_f64,
            &fx.codebook_f64,
            rows,
            in_features,
            group_size,
        )
        .expect("cpu f64 dequant");

        let mut w1 = exlr8_dequant(
            version,
            &fx.packed_dev,
            &fx.scales_dev,
            &fx.codebook_dev,
            group_size as i32,
            Dtype::Float32,
        )
        .expect("metal dequant run 1");
        let w1_vals = w1.to_f32_vec(rows * in_features).expect("eval w1");

        // Gates 1 & 2 (dequant): finiteness and FP64 reference parity.
        check_gates_1_and_2(&w1_vals, &expected_w, 1e-5, 1e-5)
            .unwrap_or_else(|f| panic!("EXLR8 v{} dequant failed: {f:?}", version.as_u8()));

        // Gate 4 (dequant): bit-exact 0-ULP determinism.
        let mut w2 = exlr8_dequant(
            version,
            &fx.packed_dev,
            &fx.scales_dev,
            &fx.codebook_dev,
            group_size as i32,
            Dtype::Float32,
        )
        .expect("metal dequant run 2");
        let w2_vals = w2.to_f32_vec(rows * in_features).expect("eval w2");
        for (i, (a, b)) in w1_vals.iter().zip(w2_vals.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "EXLR8 v{} dequant non-determinism at index {i}",
                version.as_u8()
            );
        }

        // Fused GEMV: Gates 1, 2, 4.
        let x_host = asymmetric_vector(m * in_features);
        let x_f64: Vec<f64> = x_host.iter().map(|&v| f64::from(v)).collect();
        let expected_y = exlr8_gemv_cpu_f64(
            version,
            &x_f64,
            m,
            &fx.packed_host,
            &fx.scales_f64,
            &fx.codebook_f64,
            rows,
            in_features,
            group_size,
        )
        .expect("cpu f64 gemv");

        let x_dev = InlineArray::from_f32_slice(&x_host, &[m as i32, in_features as i32]);
        let mut y1 = exlr8_gemv(
            version,
            &x_dev,
            &fx.packed_dev,
            &fx.scales_dev,
            &fx.codebook_dev,
            group_size as i32,
            Dtype::Float32,
        )
        .expect("metal gemv run 1");
        let y1_vals = y1.to_f32_vec(m * rows).expect("eval y1");
        check_gates_1_and_2(&y1_vals, &expected_y, 1e-4, 1e-4)
            .unwrap_or_else(|f| panic!("EXLR8 v{} gemv failed: {f:?}", version.as_u8()));

        let mut y2 = exlr8_gemv(
            version,
            &x_dev,
            &fx.packed_dev,
            &fx.scales_dev,
            &fx.codebook_dev,
            group_size as i32,
            Dtype::Float32,
        )
        .expect("metal gemv run 2");
        let y2_vals = y2.to_f32_vec(m * rows).expect("eval y2");
        for (i, (a, b)) in y1_vals.iter().zip(y2_vals.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "EXLR8 v{} gemv non-determinism at index {i}",
                version.as_u8()
            );
        }
    }
}

#[test]
fn gate_3_exlr8_shape_stride_and_error_edges() {
    for version in [Exlr8Version::V2, Exlr8Version::V4] {
        let rows = 9usize;
        let in_features = 64usize;
        let group_size = 32usize;
        let fx = Exlr8Fixture::build(version, rows, in_features, group_size);

        // 1) Non-contiguous transposed 2D input `[in_features, m].T -> [m, in_features]`.
        let m = 5usize;
        let base = asymmetric_vector(in_features * m);
        let t = InlineArray::from_f32_slice(&base, &[in_features as i32, m as i32]);
        let transposed = t.transpose_axes(&[1, 0]);
        let mut host_t = vec![0.0f64; m * in_features];
        for c in 0..in_features {
            for r in 0..m {
                host_t[r * in_features + c] = f64::from(base[c * m + r]);
            }
        }
        let expected_t = exlr8_gemv_cpu_f64(
            version,
            &host_t,
            m,
            &fx.packed_host,
            &fx.scales_f64,
            &fx.codebook_f64,
            rows,
            in_features,
            group_size,
        )
        .expect("cpu f64 transposed gemv");
        let mut y_t = exlr8_gemv(
            version,
            &transposed,
            &fx.packed_dev,
            &fx.scales_dev,
            &fx.codebook_dev,
            group_size as i32,
            Dtype::Float32,
        )
        .expect("non-contiguous transposed gemv");
        let y_t_vals = y_t.to_f32_vec(m * rows).expect("eval transposed gemv");
        check_gates_1_and_2(&y_t_vals, &expected_t, 1e-4, 1e-4)
            .expect("EXLR8 transposed GEMV parity");

        // 2) 1D vector and 3D batched sequence + large-batch `exlr8_matmul` (M = 40 > 32).
        let x_1d_host = asymmetric_vector(in_features);
        let x_1d_f64: Vec<f64> = x_1d_host.iter().map(|&v| f64::from(v)).collect();
        let exp_1d = exlr8_gemv_cpu_f64(
            version,
            &x_1d_f64,
            1,
            &fx.packed_host,
            &fx.scales_f64,
            &fx.codebook_f64,
            rows,
            in_features,
            group_size,
        )
        .expect("cpu 1d");
        let x_1d = InlineArray::from_f32_slice(&x_1d_host, &[in_features as i32]);
        let mut y_1d = exlr8_gemv(
            version,
            &x_1d,
            &fx.packed_dev,
            &fx.scales_dev,
            &fx.codebook_dev,
            group_size as i32,
            Dtype::Float32,
        )
        .expect("1d gemv");
        assert_eq!(y_1d.shape(), &[rows as i32]);
        let y_1d_vals = y_1d.to_f32_vec(rows).expect("eval 1d");
        check_gates_1_and_2(&y_1d_vals, &exp_1d, 1e-4, 1e-4).expect("1d parity");

        let x_3d_host = asymmetric_vector(2 * 3 * in_features);
        let x_3d_f64: Vec<f64> = x_3d_host.iter().map(|&v| f64::from(v)).collect();
        let exp_3d = exlr8_gemv_cpu_f64(
            version,
            &x_3d_f64,
            6,
            &fx.packed_host,
            &fx.scales_f64,
            &fx.codebook_f64,
            rows,
            in_features,
            group_size,
        )
        .expect("cpu 3d");
        let x_3d = InlineArray::from_f32_slice(&x_3d_host, &[2, 3, in_features as i32]);
        let mut y_3d = exlr8_gemv(
            version,
            &x_3d,
            &fx.packed_dev,
            &fx.scales_dev,
            &fx.codebook_dev,
            group_size as i32,
            Dtype::Float32,
        )
        .expect("3d gemv");
        assert_eq!(y_3d.shape(), &[2, 3, rows as i32]);
        let y_3d_vals = y_3d.to_f32_vec(6 * rows).expect("eval 3d");
        check_gates_1_and_2(&y_3d_vals, &exp_3d, 1e-4, 1e-4).expect("3d parity");

        let large_m = 40usize;
        let x_big_host = asymmetric_vector(large_m * in_features);
        let x_big_f64: Vec<f64> = x_big_host.iter().map(|&v| f64::from(v)).collect();
        let exp_big = exlr8_gemv_cpu_f64(
            version,
            &x_big_f64,
            large_m,
            &fx.packed_host,
            &fx.scales_f64,
            &fx.codebook_f64,
            rows,
            in_features,
            group_size,
        )
        .expect("cpu large batch");
        let x_big = InlineArray::from_f32_slice(&x_big_host, &[large_m as i32, in_features as i32]);
        let mut y_big = exlr8_matmul(
            version,
            &x_big,
            &fx.packed_dev,
            &fx.scales_dev,
            &fx.codebook_dev,
            group_size as i32,
            Dtype::Float32,
        )
        .expect("large batch matmul");
        let y_big_vals = y_big.to_f32_vec(large_m * rows).expect("eval big");
        check_gates_1_and_2(&y_big_vals, &exp_big, 1e-4, 1e-4).expect("large batch parity");

        // 3) Empty valid batch preserves shape without crashing.
        let empty_x = InlineArray::zeros(&[0, in_features as i32], Dtype::Float32.as_i32());
        let empty_y = exlr8_gemv(
            version,
            &empty_x,
            &fx.packed_dev,
            &fx.scales_dev,
            &fx.codebook_dev,
            group_size as i32,
            Dtype::Float32,
        )
        .expect("empty batch gemv");
        assert_eq!(empty_y.shape(), &[0, rows as i32]);

        // 4) Invalid dimensions / group sizes / dtypes must fail closed.
        let bad_x = InlineArray::from_f32_slice(&asymmetric_vector(48), &[1, 48]);
        assert!(
            exlr8_gemv(
                version,
                &bad_x,
                &fx.packed_dev,
                &fx.scales_dev,
                &fx.codebook_dev,
                group_size as i32,
                Dtype::Float32,
            )
            .is_err()
        );
        assert!(
            exlr8_dequant(
                version,
                &fx.packed_dev,
                &fx.scales_dev,
                &fx.codebook_dev,
                24,
                Dtype::Float32,
            )
            .is_err()
        );
    }
}

#[test]
fn gate_5_exlr8_v2_and_v4_planted_fault_sensitivity() {
    for version in [Exlr8Version::V2, Exlr8Version::V4] {
        let rows = 8usize;
        let in_features = 64usize;
        let group_size = 32usize;
        let m = 3usize;
        let fx = Exlr8Fixture::build(version, rows, in_features, group_size);

        let x_host = asymmetric_vector(m * in_features);
        let x_f64: Vec<f64> = x_host.iter().map(|&v| f64::from(v)).collect();
        let reference = exlr8_gemv_cpu_f64(
            version,
            &x_f64,
            m,
            &fx.packed_host,
            &fx.scales_f64,
            &fx.codebook_f64,
            rows,
            in_features,
            group_size,
        )
        .expect("cpu f64 gemv baseline");

        let x_dev = InlineArray::from_f32_slice(&x_host, &[m as i32, in_features as i32]);
        let mut y = exlr8_gemv(
            version,
            &x_dev,
            &fx.packed_dev,
            &fx.scales_dev,
            &fx.codebook_dev,
            group_size as i32,
            Dtype::Float32,
        )
        .expect("metal gemv baseline");
        let clean = y.to_f32_vec(m * rows).expect("eval clean gemv");

        // Sanity: clean output passes Gates 1 & 2.
        assert!(check_gates_1_and_2(&clean, &reference, 1e-4, 1e-4).is_ok());

        // Planted Fault A: injected NaN MUST trip Gate 1.
        let mut with_nan = clean.clone();
        with_nan[5] = f32::NAN;
        assert!(matches!(
            check_gates_1_and_2(&with_nan, &reference, 1e-4, 1e-4),
            Err(GateFailure::NonFinite { index: 5 })
        ));

        // Planted Fault B: sign flip (-y) MUST trip Gate 2.
        let flipped: Vec<f32> = clean.iter().map(|&v| -v).collect();
        assert!(matches!(
            check_gates_1_and_2(&flipped, &reference, 1e-4, 1e-4),
            Err(GateFailure::ParityMismatch { .. })
        ));

        // Planted Fault C: off-by-one stride / cyclic shift MUST trip Gate 2.
        let mut shifted = clean.clone();
        shifted.rotate_left(1);
        assert!(matches!(
            check_gates_1_and_2(&shifted, &reference, 1e-4, 1e-4),
            Err(GateFailure::ParityMismatch { .. })
        ));

        // Planted Fault D: stale additive bias MUST trip Gate 2.
        let biased: Vec<f32> = clean.iter().map(|&v| v + 0.05).collect();
        assert!(matches!(
            check_gates_1_and_2(&biased, &reference, 1e-4, 1e-4),
            Err(GateFailure::ParityMismatch { .. })
        ));

        // Planted Fault E: single-bit trellis corruption in packed weights MUST trip Gate 2.
        let mut corrupted_packed = fx.packed_host.clone();
        corrupted_packed[0] ^= 0x0000_0001;
        let words_per_row = version.expected_words_per_row(in_features).expect("words") as i32;
        let bad_packed_dev =
            InlineArray::from_u32_slice(&corrupted_packed, &[rows as i32, words_per_row]);
        let mut y_corrupt = exlr8_gemv(
            version,
            &x_dev,
            &bad_packed_dev,
            &fx.scales_dev,
            &fx.codebook_dev,
            group_size as i32,
            Dtype::Float32,
        )
        .expect("corrupted gemv");
        let corrupt_vals = y_corrupt.to_f32_vec(m * rows).expect("eval corrupt gemv");
        assert!(matches!(
            check_gates_1_and_2(&corrupt_vals, &reference, 1e-4, 1e-4),
            Err(GateFailure::ParityMismatch { .. })
        ));
    }
}
