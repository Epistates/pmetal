//! Pure-Rust math primitives for the TurboQuant cache.
//!
//! No external dependencies beyond `rand` and InlineArray marshalling —
//! every function here is deterministic in its inputs so
//! call sites can rely on byte-identical results across crates.

use std::collections::HashMap;
use std::f32::consts::PI;
use std::sync::{Arc, Mutex, OnceLock};

use rand::{RngExt, rngs::StdRng};

pub use super::codebook::beta_codebook;
#[cfg(test)]
pub(super) use super::codebook::build_beta_codebook;

/// Seed of the rotation matrices: fixed, so a cache built today decodes the
/// same everywhere.
const ROTATION_SEED: u64 = 0x5442_5155_414e_544d;

/// Gram-Schmidt QR decomposition of a Gaussian random matrix.
///
/// Returns a row-major [dim × dim] orthogonal matrix Q (f32).
pub(crate) fn generate_random_orthogonal(dim: usize, rng: &mut StdRng) -> Vec<f32> {
    let mut q = vec![0.0f64; dim * dim];

    for column in 0..dim {
        let mut candidate = vec![0.0f64; dim];
        loop {
            for v in &mut candidate {
                *v = f64::from(sample_standard_normal(rng));
            }
            // Gram-Schmidt orthogonalisation against previous columns.
            for prev in 0..column {
                let prev_col = &q[prev * dim..(prev + 1) * dim];
                let dot = dot_f64(&candidate, prev_col);
                for (v, &p) in candidate.iter_mut().zip(prev_col.iter()) {
                    *v -= dot * p;
                }
            }
            let norm = dot_f64(&candidate, &candidate).sqrt();
            if norm > 1e-8 {
                for (row, &v) in candidate.iter().enumerate() {
                    q[column * dim + row] = v / norm;
                }
                break;
            }
        }
    }

    // Convert from column-major to row-major.
    let mut row_major = vec![0.0f32; dim * dim];
    for row in 0..dim {
        for col in 0..dim {
            row_major[row * dim + col] = q[col * dim + row] as f32;
        }
    }
    row_major
}

/// The fixed Haar-random orthogonal matrix `Π` for vectors of `dim`
/// coordinates, row-major `[dim, dim]` f32. Deterministic in `dim`; computed
/// once per process.
pub(crate) fn rotation_matrix(dim: usize) -> Arc<Vec<f32>> {
    static CACHE: OnceLock<Mutex<HashMap<usize, Arc<Vec<f32>>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache.lock().expect("rotation cache poisoned");
    Arc::clone(guard.entry(dim).or_insert_with(|| {
        let mut rng =
            <StdRng as rand::SeedableRng>::seed_from_u64(ROTATION_SEED ^ ((dim as u64) << 32));
        Arc::new(generate_random_orthogonal(dim, &mut rng))
    }))
}

/// Row-major [dim × dim] Gaussian random matrix for QJL projection.
#[cfg(any(test, feature = "native-models"))]
pub(crate) fn generate_random_projection(dim: usize, rng: &mut StdRng) -> Vec<f32> {
    let mut projection = Vec::with_capacity(dim * dim);
    for _ in 0..(dim * dim) {
        projection.push(sample_standard_normal(rng));
    }
    projection
}

/// Box-Muller transform for standard normal sampling.
fn sample_standard_normal(rng: &mut StdRng) -> f32 {
    let u1: f32 = rng.random();
    let u1 = u1.max(1e-7);
    let u2: f32 = rng.random();
    (-2.0f32 * u1.ln()).sqrt() * (2.0f32 * PI * u2).cos()
}

fn dot_f64(lhs: &[f64], rhs: &[f64]) -> f64 {
    lhs.iter().zip(rhs.iter()).map(|(a, b)| a * b).sum()
}

/// Sample `dim` independent Rademacher (±1) signs into an `f32` vector.
///
/// Used to randomize the signed-FWHT rotation so it matches the statistical
/// guarantees of a Haar-random orthogonal matrix in `O(d log d)` time. Exposed
/// publicly so other crates can build identical sign vectors for their own
/// TurboQuant core (deterministic seed → byte-identical signs across crates).
pub fn generate_rademacher_signs(dim: usize, rng: &mut StdRng) -> Vec<f32> {
    (0..dim)
        .map(|_| if rng.random::<bool>() { 1.0 } else { -1.0 })
        .collect()
}

fn fwht_in_place(values: &mut [f32]) {
    let len = values.len();
    debug_assert!(len.is_power_of_two());
    let mut h = 1usize;
    while h < len {
        let step = h << 1;
        let mut i = 0usize;
        while i < len {
            for j in i..i + h {
                let a = values[j];
                let b = values[j + h];
                values[j] = a + b;
                values[j + h] = a - b;
            }
            i += step;
        }
        h = step;
    }
}

/// Apply a randomized signed Walsh–Hadamard transform to one row in place.
///
/// Computes `output = D_left · H · D_right · input`, where `D_*` are diagonal
/// Rademacher (±1) sign matrices and `H` is the unnormalized Walsh–Hadamard
/// matrix. With the included `1/sqrt(d)` scale this produces a uniform random
/// orthogonal transform — the same statistical guarantee as a Haar-random
/// rotation for TurboQuant, but in `O(d log d)` time and `O(d)` memory instead
/// of the `O(d²)` cost of a dense matmul.
///
/// `values.len()` must be a power of two; both sign vectors must match.
pub fn signed_fwht_forward(values: &mut [f32], left_signs: &[f32], right_signs: &[f32]) {
    debug_assert_eq!(values.len(), left_signs.len());
    debug_assert_eq!(values.len(), right_signs.len());
    for (v, &s) in values.iter_mut().zip(right_signs.iter()) {
        *v *= s;
    }
    fwht_in_place(values);
    let scale = 1.0f32 / (values.len() as f32).sqrt();
    for (v, &left) in values.iter_mut().zip(left_signs.iter()) {
        *v *= left * scale;
    }
}
