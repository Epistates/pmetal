//! Allocation counts and f64 numerical parity oracle for UniPC multistep schedule math.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal-video/src/unipc_schedule.rs"]
mod unipc_schedule;
use unipc_schedule::{
    MultistepUpdateCoeffs, UniPPlan, UnipcScheduleError, UnipcScheduleParams, alpha_sigma,
    bh_factor, build_unipc_schedule, coefficients, compute_uni_c_coeffs, compute_uni_p_coeffs,
    h_phi_k_taylor, lambda_of, phi_rhs,
};

struct Counter;
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicIsize = AtomicIsize::new(0);

#[global_allocator]
static MEMORY: Counter = Counter;

unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        BYTES.fetch_add(layout.size(), Relaxed);
        LIVE.fetch_add(layout.size() as isize, Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        BYTES.fetch_add(size, Relaxed);
        LIVE.fetch_add(size as isize - layout.size() as isize, Relaxed);
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as isize, Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        actual.is_finite(),
        "{label}: actual value is not finite ({actual})"
    );
    let scale = expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tol * scale,
        "{label}: actual={actual:.16e}, expected={expected:.16e}, diff={:.3e}",
        (actual - expected).abs()
    );
}

fn oracle_lambda(sigma: f64) -> f64 {
    (1.0 - sigma).ln() - sigma.ln()
}

fn oracle_bh(solver_type: &str, hh: f64) -> f64 {
    match solver_type {
        "bh1" => hh,
        "bh2" => hh.exp_m1(),
        _ => panic!("unexpected solver_type"),
    }
}

fn oracle_h_phi_k_taylor(hh: f64, k: usize) -> f64 {
    let mut fact = 1.0f64;
    for m in 2..=k {
        fact *= m as f64;
    }
    let mut term = hh / (fact * (k + 1) as f64);
    let mut sum = term;
    for n in 2..=32 {
        term *= hh / (k + n) as f64;
        sum += term;
        if term.abs() <= 1e-16 * sum.abs() {
            break;
        }
    }
    sum
}

fn oracle_phi_rhs(hh: f64, order: usize, b_h: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(order);
    let mut fact = 1.0f64;
    if hh.abs() < 1e-2 {
        for i in 1..=order {
            out.push(oracle_h_phi_k_taylor(hh, i) * fact / b_h);
            fact *= (i + 1) as f64;
        }
    } else {
        let mut h_phi_k = hh.exp_m1() / hh - 1.0;
        for i in 1..=order {
            out.push(h_phi_k * fact / b_h);
            fact *= (i + 1) as f64;
            h_phi_k = h_phi_k / hh - 1.0 / fact;
        }
    }
    out
}

fn oracle_solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for col in 0..n {
        let mut piv = col;
        let mut best = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            if row[col].abs() > best {
                best = row[col].abs();
                piv = r;
            }
        }
        assert!(best >= 1e-18, "oracle encountered singular matrix");
        a.swap(col, piv);
        b.swap(col, piv);
        let d = a[col][col];
        for j in col..n {
            a[col][j] /= d;
        }
        b[col] /= d;
        for r in 0..n {
            if r == col {
                continue;
            }
            let f = a[r][col];
            for j in col..n {
                a[r][j] -= f * a[col][j];
            }
            b[r] -= f * b[col];
        }
    }
    b
}

fn oracle_schedule(
    num_train_timesteps: usize,
    shift: f32,
    final_sigmas_type: &str,
    n: usize,
) -> (Vec<f32>, Vec<f32>) {
    let t_max = num_train_timesteps as f32;
    let start = 1.0f32;
    let end = 1.0f32 / t_max;
    let mut sigmas = Vec::with_capacity(n + 1);
    for i in 0..n {
        let s = start + (end - start) * (i as f32) / (n as f32);
        sigmas.push(shift * s / ((1.0 - s) + shift * s));
    }
    if let Some(first) = sigmas.first_mut()
        && (*first - 1.0).abs() < 1e-6
    {
        *first -= 1e-6;
    }
    let timesteps: Vec<f32> = sigmas.iter().map(|&s| (s * t_max).round()).collect();
    let last = if final_sigmas_type == "sigma_min" {
        sigmas[n - 1]
    } else {
        0.0
    };
    sigmas.push(last);
    (sigmas, timesteps)
}

fn oracle_coeffs(
    sigmas: &[f32],
    step_index: usize,
    order: usize,
    predict_x0: bool,
    solver_type: &str,
    is_corrector: bool,
) -> Option<MultistepUpdateCoeffs> {
    let (sigma_t, sigma_s0) = if is_corrector {
        (
            f64::from(sigmas[step_index]),
            f64::from(sigmas[step_index - 1]),
        )
    } else {
        (
            f64::from(sigmas[step_index + 1]),
            f64::from(sigmas[step_index]),
        )
    };
    if sigma_t == sigma_s0 || (!is_corrector && sigma_t == 0.0) {
        return None;
    }
    let (sample_scale, model_scale) = if predict_x0 {
        (sigma_t / sigma_s0, 1.0 - sigma_t)
    } else {
        ((1.0 - sigma_t) / (1.0 - sigma_s0), sigma_t)
    };
    let lambda_t = oracle_lambda(sigma_t);
    let lambda_s0 = oracle_lambda(sigma_s0);
    let h = lambda_t - lambda_s0;
    if h == 0.0 || !h.is_finite() {
        return None;
    }
    let mut rks = Vec::with_capacity(order);
    for i in 1..order {
        let si = if is_corrector {
            step_index - (i + 1)
        } else {
            step_index - i
        };
        let lambda_si = oracle_lambda(f64::from(sigmas[si]));
        rks.push((lambda_si - lambda_s0) / h);
    }
    rks.push(1.0);
    let hh = if predict_x0 { -h } else { h };
    let h_phi_1 = hh.exp_m1();
    let b_h = oracle_bh(solver_type, hh);
    if b_h == 0.0 || !b_h.is_finite() {
        return None;
    }
    let r_mat: Vec<Vec<f64>> = (1..=order)
        .map(|i| rks.iter().map(|&r| r.powi((i - 1) as i32)).collect())
        .collect();
    let b_vec = oracle_phi_rhs(hh, order, b_h);
    let rhos = if is_corrector {
        if order == 1 {
            vec![0.5]
        } else {
            oracle_solve(r_mat, b_vec)
        }
    } else if order <= 1 {
        Vec::new()
    } else if order == 2 {
        vec![0.5]
    } else {
        let n_sub = order - 1;
        let r_sub: Vec<Vec<f64>> = r_mat[..n_sub]
            .iter()
            .map(|row| row[..n_sub].to_vec())
            .collect();
        oracle_solve(r_sub, b_vec[..n_sub].to_vec())
    };
    Some(MultistepUpdateCoeffs {
        sample_scale,
        model_scale,
        h_phi_1,
        b_h,
        rks,
        rhos,
    })
}

fn verify_coeffs(actual: &MultistepUpdateCoeffs, expected: &MultistepUpdateCoeffs, label: &str) {
    assert_close(actual.sample_scale, expected.sample_scale, 1e-11, label);
    assert_close(actual.model_scale, expected.model_scale, 1e-11, label);
    assert_close(actual.h_phi_1, expected.h_phi_1, 1e-11, label);
    assert_close(actual.b_h, expected.b_h, 1e-11, label);
    assert_eq!(actual.rks.len(), expected.rks.len(), "{label} rks len");
    assert_eq!(actual.rhos.len(), expected.rhos.len(), "{label} rhos len");
    for (k, (&a, &e)) in actual.rks.iter().zip(&expected.rks).enumerate() {
        assert_close(a, e, 1e-11, &format!("{label} rk[{k}]"));
    }
    for (k, (&a, &e)) in actual.rhos.iter().zip(&expected.rhos).enumerate() {
        assert_close(a, e, 1e-11, &format!("{label} rho[{k}]"));
    }
}

#[inline(never)]
fn run_pass(seed_tag: u64) -> usize {
    let live_before = LIVE.load(Relaxed);
    let mut bytes = 0usize;

    // 1. Elementary math parity checks.
    for &sigma in &[1e-4_f64, 0.05, 0.25, 0.5, 0.75, 0.99, 1.0 - 1e-6] {
        let (a, s) = alpha_sigma(black_box(sigma));
        assert_close(a, 1.0 - sigma, 1e-15, "alpha");
        assert_close(s, sigma, 1e-15, "sigma");
        assert_close(
            lambda_of(black_box(sigma)),
            oracle_lambda(sigma),
            1e-13,
            "lambda",
        );
        let (c_s, c_m) = coefficients(true, sigma, (sigma * 0.5).max(1e-5));
        assert_close(
            c_s,
            (sigma * 0.5).max(1e-5) / sigma,
            1e-14,
            "coeffs x0 sample",
        );
        assert_close(c_m, 1.0 - (sigma * 0.5).max(1e-5), 1e-14, "coeffs x0 model");
        let (e_s, e_m) = coefficients(false, sigma, (sigma * 0.5).max(1e-5));
        assert_close(
            e_s,
            (1.0 - (sigma * 0.5).max(1e-5)) / (1.0 - sigma),
            1e-14,
            "coeffs eps sample",
        );
        assert_close(e_m, (sigma * 0.5).max(1e-5), 1e-14, "coeffs eps model");
    }

    // 2. Schedule generation across flow shifts 1.0..=12.0, step counts, orders, terminal types.
    let shifts = [1.0_f32, 2.0, 3.0, 5.0, 7.5, 12.0];
    let step_counts = [1usize, 2, 3, 6, 12, 20, 30, 50];
    let orders = [1usize, 2, 3];
    let solver_types = ["bh1", "bh2"];
    let final_types = ["zero", "sigma_min"];

    for &shift in &shifts {
        for &n in &step_counts {
            for &order in &orders {
                let final_type = final_types[(n + order + (seed_tag as usize)) % final_types.len()];
                let params = UnipcScheduleParams {
                    num_train_timesteps: 1000,
                    flow_shift: shift,
                    solver_order: order,
                    final_sigmas_type: final_type,
                    use_flow_sigmas: true,
                    use_dynamic_shifting: false,
                };
                let before = BYTES.load(Relaxed);
                let sched = build_unipc_schedule(black_box(&params), black_box(n), black_box(None))
                    .expect("valid schedule");
                bytes += BYTES.load(Relaxed) - before;

                let (exp_sigmas, exp_ts) = oracle_schedule(1000, shift, final_type, n);
                assert_eq!(sched.history_len, order.min(n));
                assert_eq!(sched.sigmas.len(), n + 1);
                assert_eq!(sched.timesteps.len(), n);
                assert!(sched.sigmas.iter().all(|s| s.is_finite()));
                assert!(sched.timesteps.iter().all(|t| t.is_finite()));
                assert!(sched.sigmas[..n].windows(2).all(|w| w[0] > w[1]));
                assert_eq!(sched.sigmas, exp_sigmas);
                assert_eq!(sched.timesteps, exp_ts);

                // Verify dynamic shift with mu = shift.ln() matches static grid tightly.
                let dyn_params = UnipcScheduleParams {
                    use_dynamic_shifting: true,
                    ..params
                };
                let before = BYTES.load(Relaxed);
                let dyn_sched = build_unipc_schedule(
                    black_box(&dyn_params),
                    black_box(n),
                    black_box(Some(shift.ln())),
                )
                .expect("valid dynamic schedule");
                bytes += BYTES.load(Relaxed) - before;
                assert_eq!(dyn_sched.history_len, sched.history_len);
                for (&ds, &ss) in dyn_sched.sigmas.iter().zip(&sched.sigmas) {
                    assert_close(f64::from(ds), f64::from(ss), 1e-6, "dynamic sigma");
                }
            }
        }
    }

    // 3. Full multistep UniP / UniC coefficient trajectories across orders 1, 2, 3.
    for &shift in &[1.0_f32, 3.0, 5.0, 12.0] {
        for &order in &orders {
            for &solver_type in &solver_types {
                for &predict_x0 in &[true, false] {
                    let final_type = if predict_x0 { "zero" } else { "sigma_min" };
                    let n = match (order, solver_type) {
                        (3, "bh2") => 40,
                        (2, _) => 24,
                        _ => 12,
                    };
                    let params = UnipcScheduleParams {
                        num_train_timesteps: 1000,
                        flow_shift: shift,
                        solver_order: order,
                        final_sigmas_type: final_type,
                        use_flow_sigmas: true,
                        use_dynamic_shifting: false,
                    };
                    let before = BYTES.load(Relaxed);
                    let sched =
                        build_unipc_schedule(&params, n, None).expect("trajectory schedule");
                    bytes += BYTES.load(Relaxed) - before;

                    let mut lower_order_nums = 0usize;
                    let mut this_order = 1usize;
                    for step_index in 0..n {
                        if step_index > 0 {
                            let before = BYTES.load(Relaxed);
                            let got_c = compute_uni_c_coeffs(
                                black_box(&sched.sigmas),
                                black_box(step_index),
                                black_box(this_order),
                                black_box(predict_x0),
                                black_box(solver_type),
                            )
                            .expect("uni_c");
                            bytes += BYTES.load(Relaxed) - before;

                            let exp_c = oracle_coeffs(
                                &sched.sigmas,
                                step_index,
                                this_order,
                                predict_x0,
                                solver_type,
                                true,
                            );
                            match (black_box(got_c), exp_c) {
                                (Some(a), Some(e)) => verify_coeffs(&a, &e, "uni_c"),
                                (None, None) => {}
                                (a, e) => panic!("uni_c plan mismatch: got={a:?}, exp={e:?}"),
                            }
                        }

                        let max_order = sched.history_len;
                        this_order = max_order
                            .min(n - step_index)
                            .min(lower_order_nums + 1)
                            .max(1);

                        let before = BYTES.load(Relaxed);
                        let got_p = compute_uni_p_coeffs(
                            black_box(&sched.sigmas),
                            black_box(step_index),
                            black_box(this_order),
                            black_box(predict_x0),
                            black_box(solver_type),
                        )
                        .expect("uni_p");
                        bytes += BYTES.load(Relaxed) - before;

                        let sigma_t = f64::from(sched.sigmas[step_index + 1]);
                        let sigma_s0 = f64::from(sched.sigmas[step_index]);
                        let exp_p = oracle_coeffs(
                            &sched.sigmas,
                            step_index,
                            this_order,
                            predict_x0,
                            solver_type,
                            false,
                        );
                        match (black_box(got_p), exp_p) {
                            (UniPPlan::CleanSample, None) if sigma_t == 0.0 => {}
                            (UniPPlan::Identity, None) if sigma_t == sigma_s0 => {}
                            (UniPPlan::Update(a), Some(e)) => verify_coeffs(&a, &e, "uni_p"),
                            (a, e) => panic!("uni_p plan mismatch: got={a:?}, exp={e:?}"),
                        }

                        if lower_order_nums < max_order {
                            lower_order_nums += 1;
                        }
                    }
                }
            }
        }
    }

    // 4. Small-step Taylor branch and boundary/error guards.
    for &hh in &[1e-8_f64, -1e-6, 5e-3, -5e-3, 2e-2, -0.5] {
        let b_h = bh_factor("bh2", hh).expect("bh2");
        let before = BYTES.load(Relaxed);
        let got_rhs = phi_rhs(black_box(hh), black_box(3), black_box(b_h));
        bytes += BYTES.load(Relaxed) - before;
        let exp_rhs = oracle_phi_rhs(hh, 3, b_h);
        assert_eq!(got_rhs.len(), exp_rhs.len());
        for (i, (&a, &e)) in got_rhs.iter().zip(&exp_rhs).enumerate() {
            assert_close(a, e, 1e-11, &format!("phi_rhs[{i}] hh={hh}"));
        }
    }
    assert_close(
        h_phi_k_taylor(1e-8, 1),
        1e-8 / 2.0 + 1e-16 / 6.0,
        1e-14,
        "taylor k=1",
    );
    assert_close(
        h_phi_k_taylor(1e-8, 2),
        1e-8 / 6.0 + 1e-16 / 24.0,
        1e-14,
        "taylor k=2",
    );
    assert_close(
        h_phi_k_taylor(1e-8, 3),
        1e-8 / 24.0 + 1e-16 / 120.0,
        1e-14,
        "taylor k=3",
    );

    // Equal sigmas & zero rk guards.
    assert_eq!(
        compute_uni_c_coeffs(&[0.5, 0.5, 0.25], 1, 2, true, "bh2"),
        Ok(None)
    );
    assert_eq!(
        compute_uni_p_coeffs(&[0.5, 0.5, 0.25], 0, 1, true, "bh2"),
        Ok(UniPPlan::Identity)
    );
    assert_eq!(
        compute_uni_p_coeffs(&[0.5, 0.0], 0, 1, true, "bh2"),
        Ok(UniPPlan::CleanSample)
    );
    assert!(matches!(
        compute_uni_c_coeffs(&[0.6, 0.6, 0.4], 2, 2, true, "bh2"),
        Err(UnipcScheduleError::InvalidInput(_))
    ));
    assert!(matches!(
        compute_uni_p_coeffs(&[0.6, 0.6, 0.4], 1, 2, true, "bh2"),
        Err(UnipcScheduleError::InvalidInput(_))
    ));
    assert!(matches!(
        bh_factor("invalid", 0.5),
        Err(UnipcScheduleError::InvalidConfig(_))
    ));

    // Config validation guards.
    let base = UnipcScheduleParams {
        num_train_timesteps: 1000,
        flow_shift: 5.0,
        solver_order: 2,
        final_sigmas_type: "zero",
        use_flow_sigmas: true,
        use_dynamic_shifting: false,
    };
    assert!(matches!(
        build_unipc_schedule(
            &UnipcScheduleParams {
                use_flow_sigmas: false,
                ..base
            },
            5,
            None
        ),
        Err(UnipcScheduleError::InvalidConfig(_))
    ));
    assert!(matches!(
        build_unipc_schedule(&base, 0, None),
        Err(UnipcScheduleError::InvalidInput(_))
    ));
    assert!(matches!(
        build_unipc_schedule(&base, usize::MAX, None),
        Err(UnipcScheduleError::InvalidInput(_))
    ));
    assert!(matches!(
        build_unipc_schedule(
            &UnipcScheduleParams {
                use_dynamic_shifting: true,
                ..base
            },
            5,
            None
        ),
        Err(UnipcScheduleError::InvalidInput(_))
    ));
    for bad in [0.0_f32, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(matches!(
            build_unipc_schedule(
                &UnipcScheduleParams {
                    flow_shift: bad,
                    ..base
                },
                5,
                None
            ),
            Err(UnipcScheduleError::InvalidConfig(_))
        ));
    }
    assert!(matches!(
        build_unipc_schedule(
            &UnipcScheduleParams {
                solver_order: 0,
                ..base
            },
            5,
            None
        ),
        Err(UnipcScheduleError::InvalidConfig(_))
    ));
    assert!(matches!(
        build_unipc_schedule(
            &UnipcScheduleParams {
                num_train_timesteps: 1,
                ..base
            },
            5,
            None
        ),
        Err(UnipcScheduleError::InvalidConfig(_))
    ));
    assert!(matches!(
        build_unipc_schedule(
            &UnipcScheduleParams {
                final_sigmas_type: "unknown",
                ..base
            },
            5,
            None
        ),
        Err(UnipcScheduleError::InvalidConfig(_))
    ));

    let live_after = LIVE.load(Relaxed);
    assert_eq!(
        live_after, live_before,
        "heap leak detected: live_before={live_before}, live_after={live_after}"
    );
    bytes
}

fn main() {
    let mut score = run_pass(0x2468_ace0_1357_9bdf);
    score += run_pass(0x9876_5432_10fe_dcba);
    println!("{{\"score\":{score}}}");
}
