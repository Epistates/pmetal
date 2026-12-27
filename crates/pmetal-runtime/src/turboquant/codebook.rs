//! Lloyd-Max Beta-distribution codebook construction for TurboQuant.
//!
//! Pure-std and deterministic in `(dim, bits)` so call sites can rely on
//! byte-identical centroids across crates.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

type BetaCodebookKey = (usize, u8);
type BetaCodebookCache = Mutex<HashMap<BetaCodebookKey, Arc<Vec<f32>>>>;

/// Lloyd-Max iteration cap. Convergence is linear and slows as the codebook
/// grows: 8 bits needs a few thousand sweeps, each a few hundred lookups.
const LLOYD_MAX_ITERS: usize = 20_000;
/// Lloyd-Max convergence threshold, in standard deviations of a coordinate.
const LLOYD_MAX_TOLERANCE: f64 = 1e-9;
/// Half-domain panels for the symmetric Beta-density quadrature.
const LLOYD_HALF_PANELS: usize = 128;
/// Half-width of the quadrature grid in standard deviations of a coordinate.
const LLOYD_SUPPORT_SIGMAS: f64 = 9.0;
/// Maximum codebook size kept on the stack (`bits <= 8` => `<= 128` positive centroids).
const STACK_HALF_MAX: usize = 128;

/// 6-point Gauss-Legendre nodes and weights on `[0, 1]`.
const GL6_NODES: [f64; 6] = [
    0.033_765_242_898_423_99,
    0.169_395_306_766_867_74,
    0.380_690_406_958_401_55,
    0.619_309_593_041_598_5,
    0.830_604_693_233_132_3,
    0.966_234_757_101_576,
];
const GL6_WEIGHTS: [f64; 6] = [
    0.085_662_246_189_585_17,
    0.180_380_786_524_069_3,
    0.233_956_967_286_345_52,
    0.233_956_967_286_345_52,
    0.180_380_786_524_069_3,
    0.085_662_246_189_585_17,
];

/// Lloyd-Max optimal scalar quantisation codebook for the Beta distribution.
///
/// The marginal of a random unit-sphere vector in R^d is Beta((d-1)/2, (d-1)/2),
/// supported on [-1, 1].  This solver approximates the optimal MSE centroids via
/// iterative centroid update (Voronoi quantisation).
///
/// Returns a sorted Vec of 2^bits centroids in [-1, 1].
///
/// Memoized across calls — Lloyd-Max is deterministic in `(dim, bits)`, so we
/// cache the result and reuse it for every TurboQuant core that shares the same
/// head dim and bit-width.
pub fn beta_codebook(dim: usize, bits: u8) -> Arc<Vec<f32>> {
    static CACHE: OnceLock<BetaCodebookCache> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = cache
        .lock()
        .expect("beta_codebook cache poisoned")
        .get(&(dim, bits))
    {
        return Arc::clone(hit);
    }
    let computed = Arc::new(build_beta_codebook(dim, bits));
    cache
        .lock()
        .expect("beta_codebook cache poisoned")
        .insert((dim, bits), Arc::clone(&computed));
    computed
}

/// Cumulative mass of the symmetric Beta coordinate density on `[0, u_max]`
/// under the singularity-free substitution `x = sin(u)`, where
/// `(1 - x²)^((dim - 3) / 2) dx = cos(u)^(dim - 2) du`.
///
/// The first moment has an exact closed form:
/// `∫_0^x t (1 - t²)^((dim - 3) / 2) dt = (1 - (1 - x²)^((dim - 1) / 2)) / (dim - 1)`.
///
/// Stored entirely on the stack (`LLOYD_HALF_PANELS + 1` entries) so building
/// a codebook allocates only the returned `Vec<f32>`.
struct BetaHalfMoments {
    dim: usize,
    exp_mass: f64,
    half_x: f64,
    u_max: f64,
    step_u: f64,
    total_mass: f64,
    /// Unnormalised cumulative mass at `u = i * step_u` (`mass[0] == 0.0`).
    cum_mass: [f64; LLOYD_HALF_PANELS + 1],
    /// Normalisation factor converting raw first moment to unit total mass.
    first_norm: f64,
}

impl BetaHalfMoments {
    fn new(dim: usize) -> Self {
        let half_x = (LLOYD_SUPPORT_SIGMAS / (dim as f64).sqrt()).min(1.0);
        let u_max = half_x.asin();
        let step_u = u_max / (LLOYD_HALF_PANELS as f64);
        let exp_mass = (dim as f64) - 2.0;

        let mut cum_mass = [0.0f64; LLOYD_HALF_PANELS + 1];
        let mut acc = 0.0f64;
        for i in 0..LLOYD_HALF_PANELS {
            let u0 = i as f64 * step_u;
            acc += Self::mass_panel(u0, step_u, exp_mass);
            cum_mass[i + 1] = acc;
        }
        // Full density on `[-half_x, half_x]` has mass `2 * acc`, so a half
        // interval `[0, x]` has normalised mass `m / (2 * acc)` and normalised
        // first moment `f / (2 * acc)`.
        let first_norm = 1.0 / (((dim as f64) - 1.0) * 2.0 * acc);
        Self {
            dim,
            exp_mass,
            half_x,
            u_max,
            step_u,
            total_mass: acc,
            cum_mass,
            first_norm,
        }
    }

    #[inline]
    fn mass_panel(u0: f64, du: f64, exp_mass: f64) -> f64 {
        let mut sum = 0.0f64;
        for (&node, &weight) in GL6_NODES.iter().zip(GL6_WEIGHTS.iter()) {
            let u = u0 + node * du;
            let c = u.cos().max(0.0);
            sum += weight * c.powf(exp_mass);
        }
        sum * du
    }

    /// Unnormalised mass of `[0, sin(u)]` for `u ∈ [0, u_max]`.
    #[inline]
    fn raw_mass_at_u(&self, u: f64) -> f64 {
        if u <= 0.0 {
            return 0.0;
        }
        if u >= self.u_max {
            return self.total_mass;
        }
        let pos = u / self.step_u;
        let panel = (pos.floor() as usize).min(LLOYD_HALF_PANELS - 1);
        let u0 = panel as f64 * self.step_u;
        let du = u - u0;
        self.cum_mass[panel] + Self::mass_panel(u0, du, self.exp_mass)
    }

    /// Normalised `(mass, first moment)` of `[0, x)` for `x >= 0`.
    #[inline]
    fn integral_to(&self, x: f64) -> (f64, f64) {
        if x <= 0.0 {
            return (0.0, 0.0);
        }
        if x >= self.half_x {
            let one_minus_x2 = (1.0 - self.half_x * self.half_x).max(0.0);
            let raw_first = 1.0 - one_minus_x2.powf(0.5 * ((self.dim as f64) - 1.0));
            return (0.5, raw_first * self.first_norm);
        }
        let u = x.asin();
        let raw_mass = self.raw_mass_at_u(u);
        let norm_mass = raw_mass / (2.0 * self.total_mass);
        let one_minus_x2 = (1.0 - x * x).max(0.0);
        // Use `-expm1(alpha * ln1p(-x^2))` to avoid cancellation near x = 0.
        let half_d1 = 0.5 * ((self.dim as f64) - 1.0);
        let raw_first = if x * x < 1e-3 {
            -((-x * x).ln_1p() * half_d1).exp_m1()
        } else {
            1.0 - one_minus_x2.powf(half_d1)
        };
        (norm_mass, raw_first * self.first_norm)
    }

    /// Smallest non-negative `x ∈ [0, half_x]` whose mass on `[0, x)` reaches `half_target`.
    fn positive_quantile(&self, half_target: f64) -> f64 {
        let target_raw = (half_target * 2.0 * self.total_mass).clamp(0.0, self.total_mass);
        if target_raw <= 0.0 {
            return 0.0;
        }
        if target_raw >= self.total_mass {
            return self.half_x;
        }
        let panel = self
            .cum_mass
            .partition_point(|&m| m < target_raw)
            .clamp(1, LLOYD_HALF_PANELS)
            - 1;
        let mut lo = panel as f64 * self.step_u;
        let mut hi = (panel + 1) as f64 * self.step_u;
        let base = self.cum_mass[panel];
        for _ in 0..48 {
            let mid = 0.5 * (lo + hi);
            let m = base
                + Self::mass_panel(
                    panel as f64 * self.step_u,
                    mid - panel as f64 * self.step_u,
                    self.exp_mass,
                );
            if m < target_raw {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        (0.5 * (lo + hi)).sin()
    }
}

fn solve_positive_half(moments: &BetaHalfMoments, pos: &mut [f64], dim: usize) {
    let half_count = pos.len();
    let centroid_count = half_count * 2;
    // Start from the midpoints of equal-probability positive cells.
    for (bucket, slot) in pos.iter_mut().enumerate().take(half_count) {
        let left = moments.positive_quantile(bucket as f64 / centroid_count as f64);
        let right = moments.positive_quantile((bucket as f64 + 1.0) / centroid_count as f64);
        *slot = 0.5 * (left + right);
    }

    let tolerance = LLOYD_MAX_TOLERANCE / (dim as f64).sqrt();
    for _ in 0..LLOYD_MAX_ITERS {
        let mut max_change = 0.0f64;
        // Boundary 0 is always `0.0` by exact symmetry around the origin.
        let (mut m_left, mut f_left) = (0.0f64, 0.0f64);
        let mut prev_centroid = pos[0];
        for bucket in 0..half_count {
            let next_bound = if bucket + 1 < half_count {
                0.5 * (prev_centroid + pos[bucket + 1])
            } else {
                moments.half_x
            };
            let (m_right, f_right) = moments.integral_to(next_bound);
            let cell_mass = m_right - m_left;
            let new_c = if cell_mass > 0.0 {
                (f_right - f_left) / cell_mass
            } else {
                prev_centroid
            };
            let delta = (new_c - prev_centroid).abs();
            if delta > max_change {
                max_change = delta;
            }
            if bucket + 1 < half_count {
                prev_centroid = pos[bucket + 1];
            }
            pos[bucket] = new_c;
            m_left = m_right;
            f_left = f_right;
        }
        if max_change < tolerance {
            break;
        }
    }
}

pub(super) fn build_beta_codebook(dim: usize, bits: u8) -> Vec<f32> {
    let centroid_count = 1usize << bits;
    let half_count = centroid_count / 2;
    let moments = BetaHalfMoments::new(dim);

    let mut out = vec![0.0f32; centroid_count];
    if half_count <= STACK_HALF_MAX {
        let mut pos = [0.0f64; STACK_HALF_MAX];
        solve_positive_half(&moments, &mut pos[..half_count], dim);
        for i in 0..half_count {
            let c = pos[i] as f32;
            out[half_count + i] = c;
            out[half_count - 1 - i] = -c;
        }
    } else {
        let mut pos = vec![0.0f64; half_count];
        solve_positive_half(&moments, &mut pos, dim);
        for i in 0..half_count {
            let c = pos[i] as f32;
            out[half_count + i] = c;
            out[half_count - 1 - i] = -c;
        }
    }
    out
}
