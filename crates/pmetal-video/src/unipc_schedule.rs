//! Pure-`std` UniPC multistep flow-matching schedule and coefficient math.
//!
//! Computes sigma/timestep grids, log-SNR transforms, `bh1`/`bh2` solver
//! factors, Taylor-stabilized phi integrals, and multistep predictor/corrector
//! coefficients without `Array`, `Dtype`, `serde`, or image-crate dependencies.

use std::fmt;

/// Errors produced by pure-`std` UniPC schedule and coefficient calculations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UnipcScheduleError {
    /// Invalid scheduler configuration.
    InvalidConfig(String),
    /// Invalid step input or degenerate linear system.
    InvalidInput(String),
}

impl fmt::Display for UnipcScheduleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) | Self::InvalidInput(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for UnipcScheduleError {}

/// Parameters for building a UniPC rectified-flow schedule.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UnipcScheduleParams<'a> {
    /// Total training timesteps (must be `>= 2`).
    pub num_train_timesteps: usize,
    /// Static flow-matching time shift (used when `use_dynamic_shifting` is `false`).
    pub flow_shift: f32,
    /// Predictor/corrector multistep order (must be `>= 1`).
    pub solver_order: usize,
    /// Terminal sigma behavior (`"zero"` or `"sigma_min"`).
    pub final_sigmas_type: &'a str,
    /// Wan requires rectified flow sigmas (`true`).
    pub use_flow_sigmas: bool,
    /// Whether to apply exponential dynamic shifting using `mu`.
    pub use_dynamic_shifting: bool,
}

/// Generated sigma/timestep schedule and bounded history length.
#[derive(Debug, Clone, PartialEq)]
pub struct UnipcSchedule {
    /// Sigma schedule (`timesteps.len() + 1` elements).
    pub sigmas: Vec<f32>,
    /// Discrete timesteps along the denoising trajectory.
    pub timesteps: Vec<f32>,
    /// Effective history length (`solver_order.min(num_inference_steps)`).
    pub history_len: usize,
}

/// Build the UniPC rectified-flow sigma and timestep schedule.
pub fn build_unipc_schedule(
    params: &UnipcScheduleParams<'_>,
    num_inference_steps: usize,
    mu: Option<f32>,
) -> Result<UnipcSchedule, UnipcScheduleError> {
    if !params.use_flow_sigmas {
        return Err(UnipcScheduleError::InvalidConfig(
            "Wan UniPC requires use_flow_sigmas=true (beta schedules are unsupported)".into(),
        ));
    }
    let shift = if params.use_dynamic_shifting {
        mu.ok_or_else(|| {
            UnipcScheduleError::InvalidInput(
                "dynamic UniPC shifting requires mu via set_timesteps_with_mu".into(),
            )
        })?
        .exp()
    } else {
        params.flow_shift
    };
    if num_inference_steps == 0 {
        return Err(UnipcScheduleError::InvalidInput(
            "num_inference_steps must be >= 1".into(),
        ));
    }
    if params.num_train_timesteps < 2
        || !shift.is_finite()
        || shift <= 0.0
        || params.solver_order == 0
    {
        return Err(UnipcScheduleError::InvalidConfig(
            "UniPC requires at least two training timesteps, a finite positive flow_shift and positive solver_order".into(),
        ));
    }
    let n = num_inference_steps;
    let t_max = params.num_train_timesteps as f32;
    let start = 1.0f32;
    let end = 1.0f32 / t_max;

    let mut sigmas = Vec::new();
    sigmas.try_reserve_exact(n.saturating_add(1)).map_err(|e| {
        UnipcScheduleError::InvalidInput(format!("cannot allocate {n} UniPC steps: {e}"))
    })?;
    for i in 0..n {
        // Matches np.linspace(1, 1/T, n + 1)[:-1]
        let s = start + (end - start) * (i as f32) / (n as f32);
        let shifted = shift * s / ((1.0 - s) + shift * s);
        sigmas.push(shifted);
    }
    if let Some(first) = sigmas.first_mut()
        && (*first - 1.0).abs() < 1e-6
    {
        *first -= 1e-6;
    }
    let timesteps: Vec<f32> = sigmas.iter().map(|&s| (s * t_max).round()).collect();
    // Diffusers repeats the last inference sigma for sigma_min. The
    // predictor handles that zero-width interval as the identity.
    let sigma_last = match params.final_sigmas_type {
        "sigma_min" => sigmas[n - 1],
        "zero" => 0.0,
        other => {
            return Err(UnipcScheduleError::InvalidConfig(format!(
                "unsupported final_sigmas_type '{other}'"
            )));
        }
    };
    if sigmas.iter().any(|&s| !(0.0 < s && s < 1.0)) || sigmas.windows(2).any(|s| s[0] <= s[1]) {
        return Err(UnipcScheduleError::InvalidConfig(
            "UniPC requires strictly decreasing finite sigmas below one".into(),
        ));
    }

    sigmas.push(sigma_last);

    // There can never be more history than inference steps.
    let history_len = params.solver_order.min(n);
    Ok(UnipcSchedule {
        sigmas,
        timesteps,
        history_len,
    })
}

/// Rectified-flow `(alpha, sigma)` pair for a given `sigma`.
pub fn alpha_sigma(sigma: f64) -> (f64, f64) {
    (1.0 - sigma, sigma)
}

/// Log-SNR transform `lambda(sigma) = ln(1 - sigma) - ln(sigma)`.
pub fn lambda_of(sigma: f64) -> f64 {
    let (alpha, sig) = alpha_sigma(sigma);
    alpha.ln() - sig.ln()
}

/// Solver kernel scaling factor (`"bh1"` -> `hh`, `"bh2"` -> `expm1(hh)`).
pub fn bh_factor(solver_type: &str, hh: f64) -> Result<f64, UnipcScheduleError> {
    match solver_type {
        "bh1" => Ok(hh),
        "bh2" => Ok(hh.exp_m1()),
        other => Err(UnipcScheduleError::InvalidConfig(format!(
            "unsupported UniPC solver_type '{other}'"
        ))),
    }
}

/// Base sample and model residual multipliers shared by UniP and UniC updates.
pub fn coefficients(predict_x0: bool, source: f64, target: f64) -> (f64, f64) {
    if predict_x0 {
        (target / source, 1.0 - target)
    } else {
        ((1.0 - target) / (1.0 - source), target)
    }
}

/// Compute `hh * phi_{k+1}(hh) = sum_{n=1..} hh^n / (n + k)!` accurately
/// for small `|hh|` where `(exp(hh) - 1) / hh - 1` suffers catastrophic cancellation.
pub fn h_phi_k_taylor(hh: f64, k: usize) -> f64 {
    let mut fact = 1.0f64;
    for m in 2..=k {
        fact *= m as f64;
    }
    let mut term = hh / (fact * (k + 1) as f64);
    let mut sum = term;
    for n in 2..=24 {
        term *= hh / (k + n) as f64;
        sum += term;
        if term.abs() <= 1e-16 * sum.abs() {
            break;
        }
    }
    sum
}

const STACK_ORDER_LIMIT: usize = 8;

/// Fill `out[..order]` with scaled `phi` integrals without allocating.
fn phi_rhs_into(hh: f64, order: usize, b_h: f64, out: &mut [f64]) {
    let mut fact = 1.0f64;
    if hh.abs() < 1e-2 {
        for (i, slot) in out.iter_mut().take(order).enumerate() {
            let h_phi_k = h_phi_k_taylor(hh, i + 1);
            *slot = h_phi_k * fact / b_h;
            fact *= (i + 2) as f64;
        }
    } else {
        let h_phi_1 = hh.exp_m1();
        let mut h_phi_k = h_phi_1 / hh - 1.0;
        for (i, slot) in out.iter_mut().take(order).enumerate() {
            *slot = h_phi_k * fact / b_h;
            fact *= (i + 2) as f64;
            h_phi_k = h_phi_k / hh - 1.0 / fact;
        }
    }
}

/// Right-hand side vector of scaled `phi` integrals for multistep linear solve.
pub fn phi_rhs(hh: f64, order: usize, b_h: f64) -> Vec<f64> {
    let mut b_vec = vec![0.0f64; order];
    phi_rhs_into(hh, order, b_h, &mut b_vec);
    b_vec
}

/// In-place Gaussian elimination with partial pivoting over a flat row-major
/// `n x n` matrix buffer.
fn solve_linear_flat(a: &mut [f64], b: &mut [f64], n: usize) -> Result<(), UnipcScheduleError> {
    for col in 0..n {
        let mut piv = col;
        let mut best = a[col * n + col].abs();
        for r in (col + 1)..n {
            let v = a[r * n + col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if best < 1e-18 {
            return Err(UnipcScheduleError::InvalidInput(
                "singular system in UniPC linear solve".into(),
            ));
        }
        if piv != col {
            for j in col..n {
                a.swap(col * n + j, piv * n + j);
            }
            b.swap(col, piv);
        }
        let diag = a[col * n + col];
        let col_row = col * n;
        for j in col..n {
            a[col_row + j] /= diag;
        }
        b[col] /= diag;
        for r in 0..n {
            if r == col {
                continue;
            }
            let r_row = r * n;
            let factor = a[r_row + col];
            if factor != 0.0 {
                for j in col..n {
                    a[r_row + j] -= factor * a[col_row + j];
                }
                b[r] -= factor * b[col];
            }
        }
    }
    Ok(())
}

/// Solve the `n x n` Vandermonde system for `rks[..n]` and `b_vec[..n]` on the
/// stack for small orders (`n <= STACK_ORDER_LIMIT`), avoiding matrix heap allocations.
fn solve_vandermonde(
    rks: &[f64],
    hh: f64,
    b_h: f64,
    n: usize,
) -> Result<Vec<f64>, UnipcScheduleError> {
    if n == 0 {
        return Ok(Vec::new());
    }
    if n <= STACK_ORDER_LIMIT {
        let mut a = [0.0f64; STACK_ORDER_LIMIT * STACK_ORDER_LIMIT];
        let mut b = [0.0f64; STACK_ORDER_LIMIT];
        for i in 0..n {
            let row = i * n;
            for j in 0..n {
                a[row + j] = rks[j].powi(i as i32);
            }
        }
        phi_rhs_into(hh, n, b_h, &mut b[..n]);
        solve_linear_flat(&mut a[..n * n], &mut b[..n], n)?;
        Ok(b[..n].to_vec())
    } else {
        let mut a = vec![0.0f64; n * n];
        for i in 0..n {
            let row = i * n;
            for j in 0..n {
                a[row + j] = rks[j].powi(i as i32);
            }
        }
        let mut b = phi_rhs(hh, n, b_h);
        solve_linear_flat(&mut a, &mut b, n)?;
        Ok(b)
    }
}

/// Dense Gaussian elimination with partial pivoting for small Vandermonde systems.
pub fn solve_linear(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Result<Vec<f64>, UnipcScheduleError> {
    let n = b.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    for col in 0..n {
        let mut piv = col;
        let mut best = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if best < 1e-18 {
            return Err(UnipcScheduleError::InvalidInput(
                "singular system in UniPC linear solve".into(),
            ));
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let diag = a[col][col];
        for val in a[col].iter_mut().take(n).skip(col) {
            *val /= diag;
        }
        b[col] /= diag;
        for r in 0..n {
            if r == col {
                continue;
            }
            let factor = a[r][col];
            if factor != 0.0 {
                for j in col..n {
                    a[r][j] -= factor * a[col][j];
                }
                b[r] -= factor * b[col];
            }
        }
    }
    Ok(b)
}

/// Scalar coefficients for a single UniPC predictor or corrector update.
#[derive(Debug, Clone, PartialEq)]
pub struct MultistepUpdateCoeffs {
    /// Base sample scaling factor.
    pub sample_scale: f64,
    /// Model output scaling factor.
    pub model_scale: f64,
    /// Exponential integral `hh.exp_m1()`.
    pub h_phi_1: f64,
    /// Solver kernel factor `bh_factor(solver_type, hh)`.
    pub b_h: f64,
    /// History step ratios `rk` (length `order`; last entry is `1.0`).
    pub rks: Vec<f64>,
    /// Multistep weights (`len == order` for UniC, `len == order - 1` for UniP).
    pub rhos: Vec<f64>,
}

/// Predictor plan for a single UniP step.
#[derive(Debug, Clone, PartialEq)]
pub enum UniPPlan {
    /// Zero-width or degenerate step: keep `sample` unchanged.
    Identity,
    /// Terminal `sigma_t == 0.0` step: return clean sample directly.
    CleanSample,
    /// Standard multistep update with scalar coefficients.
    Update(MultistepUpdateCoeffs),
}

/// Compute scalar coefficients for a UniC corrector update.
///
/// Returns `Ok(None)` when the update degenerates to the identity (`sigma_t == sigma_s0`,
/// non-finite/zero `h`, or non-finite/zero `b_h`).
pub fn compute_uni_c_coeffs(
    sigmas: &[f32],
    step_index: usize,
    order: usize,
    predict_x0: bool,
    solver_type: &str,
) -> Result<Option<MultistepUpdateCoeffs>, UnipcScheduleError> {
    let sigma_t = f64::from(sigmas[step_index]);
    let sigma_s0 = f64::from(sigmas[step_index - 1]);
    if sigma_t == sigma_s0 {
        return Ok(None);
    }
    let (sample_scale, model_scale) = coefficients(predict_x0, sigma_s0, sigma_t);
    let lambda_t = lambda_of(sigma_t);
    let lambda_s0 = lambda_of(sigma_s0);
    let h = lambda_t - lambda_s0;
    if h == 0.0 || !h.is_finite() {
        return Ok(None);
    }

    let mut rks = Vec::with_capacity(order);
    for i in 1..order {
        let si = step_index - (i + 1);
        let lambda_si = lambda_of(f64::from(sigmas[si]));
        let rk = (lambda_si - lambda_s0) / h;
        if rk == 0.0 || !rk.is_finite() {
            return Err(UnipcScheduleError::InvalidInput(
                "degenerate UniPC step ratio rk == 0 in UniC".into(),
            ));
        }
        rks.push(rk);
    }
    rks.push(1.0);

    let hh = if predict_x0 { -h } else { h };
    let h_phi_1 = hh.exp_m1();
    let b_h = bh_factor(solver_type, hh)?;
    if b_h == 0.0 || !b_h.is_finite() {
        return Ok(None);
    }
    let rhos = if order == 1 {
        vec![0.5]
    } else {
        solve_vandermonde(&rks, hh, b_h, order)?
    };
    Ok(Some(MultistepUpdateCoeffs {
        sample_scale,
        model_scale,
        h_phi_1,
        b_h,
        rks,
        rhos,
    }))
}

/// Compute scalar coefficients for a UniP predictor update.
pub fn compute_uni_p_coeffs(
    sigmas: &[f32],
    step_index: usize,
    order: usize,
    predict_x0: bool,
    solver_type: &str,
) -> Result<UniPPlan, UnipcScheduleError> {
    let sigma_t_raw = f64::from(sigmas[step_index + 1]);
    let sigma_s0_raw = f64::from(sigmas[step_index]);

    if sigma_t_raw == sigma_s0_raw {
        return Ok(UniPPlan::Identity);
    }
    if sigma_t_raw == 0.0 {
        return Ok(UniPPlan::CleanSample);
    }
    let (sample_scale, model_scale) = coefficients(predict_x0, sigma_s0_raw, sigma_t_raw);
    let lambda_t = lambda_of(sigma_t_raw);
    let lambda_s0 = lambda_of(sigma_s0_raw);
    let h = lambda_t - lambda_s0;
    if h == 0.0 || !h.is_finite() {
        return Ok(UniPPlan::Identity);
    }

    let mut rks = Vec::with_capacity(order);
    for i in 1..order {
        let si = step_index - i;
        let lambda_si = lambda_of(f64::from(sigmas[si]));
        let rk = (lambda_si - lambda_s0) / h;
        if rk == 0.0 || !rk.is_finite() {
            return Err(UnipcScheduleError::InvalidInput(
                "degenerate UniPC step ratio rk == 0 in UniP".into(),
            ));
        }
        rks.push(rk);
    }
    rks.push(1.0);

    let hh = if predict_x0 { -h } else { h };
    let h_phi_1 = hh.exp_m1();
    let b_h = bh_factor(solver_type, hh)?;
    if b_h == 0.0 || !b_h.is_finite() {
        return Ok(UniPPlan::Identity);
    }
    let rhos = if order <= 1 {
        Vec::new()
    } else if order == 2 {
        vec![0.5]
    } else {
        solve_vandermonde(&rks, hh, b_h, order - 1)?
    };
    Ok(UniPPlan::Update(MultistepUpdateCoeffs {
        sample_scale,
        model_scale,
        h_phi_1,
        b_h,
        rks,
        rhos,
    }))
}
