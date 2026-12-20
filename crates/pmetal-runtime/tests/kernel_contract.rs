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
