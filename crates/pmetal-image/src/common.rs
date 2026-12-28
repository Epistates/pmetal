//! Shared math, RNG, normalization, and timestep embedding helpers reused across
//! `pmetal-image` and `pmetal-video`.

use pmetal_runtime::compat::{Array, Dtype, ops};

use crate::weights::cast_if_needed;

const DEFAULT_TIMESTEP_MAX_PERIOD: f64 = 10_000.0;

/// Generate deterministic standard normal noise using SplitMix64 + Box-Muller.
///
/// Produces identical output across runs for the same `(len, seed)` without
/// mutating any global or thread-local MLX RNG state.
pub fn deterministic_gaussian_noise(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_u01 = || -> f64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
    };
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let u1 = next_u01().max(1e-12);
        let u2 = next_u01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        out.push((r * theta.cos()) as f32);
        if out.len() < len {
            out.push((r * theta.sin()) as f32);
        }
    }
    out
}

/// Unaffine RMS normalization computed in `Float32` and cast back to `x.dtype()`.
pub fn rms_norm_unit(x: &Array, eps: f32) -> Array {
    let in_dtype = x.dtype();
    let x_f32 = cast_if_needed(x.clone(), Dtype::Float32);
    let rms = x_f32
        .square()
        .mean_axis(-1, true)
        .add(&Array::from_f32(eps))
        .sqrt();
    cast_if_needed(x_f32.divide(&rms), in_dtype)
}

/// Affine RMS normalization computed in `Float32`, cast back to `x.dtype()`, and scaled by `weight`.
pub fn rms_norm(x: &Array, weight: &Array, eps: f32) -> Array {
    rms_norm_unit(x, eps).multiply(weight)
}

/// Layer normalization computed and returned in `Float32`, with optional affine `weight` and `bias`.
pub fn layer_norm(x: &Array, weight: Option<&Array>, bias: Option<&Array>, eps: f32) -> Array {
    let x_f32 = cast_if_needed(x.clone(), Dtype::Float32);
    let mean = x_f32.mean_axis(-1, true);
    let diff = x_f32.subtract(&mean);
    let var = diff.square().mean_axis(-1, true);
    let mut out = diff.divide(&var.add(&Array::from_f32(eps)).sqrt());
    if let Some(w) = weight {
        out = out.multiply(w);
    }
    if let Some(b) = bias {
        out = out.add(b);
    }
    out
}

/// Compute sinusoidal timestep embeddings `[N, dim]` in `Float32` with `[cos, sin]` ordering
/// (`flip_sin_to_cos = true`, `max_period = 10_000.0`), matching Diffusers `get_timestep_embedding`.
pub fn sinusoidal_timestep(timesteps: &Array, dim: usize) -> Array {
    let half = dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| {
            (-DEFAULT_TIMESTEP_MAX_PERIOD.ln() * (i as f64) / (half.max(1) as f64)).exp() as f32
        })
        .collect();
    let freqs = Array::from_f32_slice(&inv_freq, &[1, half as i32]);
    let ts = cast_if_needed(timesteps.reshape(&[-1, 1]), Dtype::Float32);
    let args = ts.multiply(&freqs);
    ops::concatenate_owned_axis(&[args.cos(), args.sin()], -1)
}
