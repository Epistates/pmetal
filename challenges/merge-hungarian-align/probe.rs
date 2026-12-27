//! Count requested heap bytes across `hungarian` and `hungarian_max_weight`
//! with independent exact brute-force (N<=7) and f64 dual-feasible oracles.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal-merge/src/hungarian.rs"]
mod hungarian;
use hungarian::{hungarian as solve_min, hungarian_max_weight as solve_max};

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

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }

    fn shuffle(&mut self, items: &mut [usize]) {
        for i in (1..items.len()).rev() {
            let j = self.next_usize(i + 1);
            items.swap(i, j);
        }
    }
}

const ORACLE_PENALTY: f64 = 1.0e12;

fn assert_bijection(assignment: &[usize], n: usize, label: &str) {
    assert_eq!(assignment.len(), n, "{label}: assignment length mismatch");
    let mut seen = vec![false; n];
    for (r, &c) in assignment.iter().enumerate() {
        assert!(c < n, "{label}: row {r} mapped to out-of-bounds col {c}");
        assert!(!seen[c], "{label}: duplicate column {c}");
        seen[c] = true;
    }
}

fn eval_min_f64(cost: &[Vec<f32>], assignment: &[usize]) -> f64 {
    let mut total = 0.0_f64;
    for (r, &c) in assignment.iter().enumerate() {
        let v = cost[r][c];
        total += if v.is_finite() {
            f64::from(v)
        } else {
            ORACLE_PENALTY
        };
    }
    total
}

fn eval_max_f64(weights: &[Vec<f32>], assignment: &[usize]) -> f64 {
    let mut total = 0.0_f64;
    for (r, &c) in assignment.iter().enumerate() {
        let v = weights[r][c];
        total += if v.is_finite() {
            f64::from(v)
        } else {
            -ORACLE_PENALTY
        };
    }
    total
}

fn assert_all_finite_selected(matrix: &[Vec<f32>], assignment: &[usize], label: &str) {
    for (r, &c) in assignment.iter().enumerate() {
        assert!(
            matrix[r][c].is_finite(),
            "{label}: selected non-finite entry at ({r}, {c}): {}",
            matrix[r][c]
        );
    }
}

fn brute_force_min(cost: &[Vec<f32>]) -> f64 {
    let n = cost.len();
    let mut used = vec![false; n];
    let mut best = f64::INFINITY;
    fn dfs(row: usize, acc: f64, cost: &[Vec<f32>], used: &mut [bool], best: &mut f64) {
        let n = cost.len();
        if row == n {
            if acc < *best {
                *best = acc;
            }
            return;
        }
        for c in 0..n {
            if !used[c] {
                used[c] = true;
                let v = cost[row][c];
                let w = if v.is_finite() {
                    f64::from(v)
                } else {
                    ORACLE_PENALTY
                };
                dfs(row + 1, acc + w, cost, used, best);
                used[c] = false;
            }
        }
    }
    dfs(0, 0.0, cost, &mut used, &mut best);
    best
}

fn brute_force_max(weights: &[Vec<f32>]) -> f64 {
    let n = weights.len();
    let mut used = vec![false; n];
    let mut best = f64::NEG_INFINITY;
    fn dfs(row: usize, acc: f64, weights: &[Vec<f32>], used: &mut [bool], best: &mut f64) {
        let n = weights.len();
        if row == n {
            if acc > *best {
                *best = acc;
            }
            return;
        }
        for c in 0..n {
            if !used[c] {
                used[c] = true;
                let v = weights[row][c];
                let w = if v.is_finite() {
                    f64::from(v)
                } else {
                    -ORACLE_PENALTY
                };
                dfs(row + 1, acc + w, weights, used, best);
                used[c] = false;
            }
        }
    }
    dfs(0, 0.0, weights, &mut used, &mut best);
    best
}

/// Independent f64 Kuhn-Munkres reference oracle with internal dual-feasibility
/// verification (proving global optimality by LP strong duality).
fn oracle_min_f64(matrix: &[Vec<f32>], negate: bool) -> f64 {
    let n = matrix.len();
    if n == 0 {
        return 0.0;
    }
    let entry = |r: usize, c: usize| -> f64 {
        let raw = matrix[r][c];
        if raw.is_finite() {
            if negate {
                -f64::from(raw)
            } else {
                f64::from(raw)
            }
        } else {
            ORACLE_PENALTY
        }
    };

    let mut u = vec![0.0_f64; n + 1];
    let mut v = vec![0.0_f64; n + 1];
    let mut p = vec![0_usize; n + 1];
    let mut way = vec![0_usize; n + 1];
    let mut minv = vec![0.0_f64; n + 1];
    let mut used = vec![false; n + 1];

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0_usize;
        minv.fill(f64::INFINITY);
        used.fill(false);
        way.fill(0);
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0_usize;
            for j in 1..=n {
                if !used[j] {
                    let cur = entry(i0 - 1, j - 1) - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta || j1 == 0 {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=n {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    // Verify dual feasibility and complementary slackness of the reference oracle.
    let mut max_abs = 1.0_f64;
    for r in 0..n {
        for c in 0..n {
            let w = entry(r, c);
            if w < ORACLE_PENALTY * 0.5 {
                max_abs = max_abs.max(w.abs());
            }
        }
    }
    let dual_tol = 1.0e-6 * max_abs * (n as f64);
    for r in 0..n {
        for c in 0..n {
            let w = entry(r, c);
            assert!(
                u[r + 1] + v[c + 1] <= w + dual_tol,
                "oracle dual infeasible at ({r},{c})"
            );
        }
    }
    let mut primal = 0.0_f64;
    let mut dual = 0.0_f64;
    for i in 1..=n {
        dual += u[i] + v[i];
        primal += entry(p[i] - 1, i - 1);
    }
    assert!(
        (primal - dual).abs() <= dual_tol,
        "oracle strong duality gap: primal={primal}, dual={dual}"
    );
    primal
}

fn check_and_measure_min(
    cost: &[Vec<f32>],
    tol: f64,
    require_finite: bool,
    use_bruteforce: bool,
    label: &str,
) -> usize {
    let n = cost.len();
    let live_before = LIVE.load(Relaxed);
    let bytes_before = BYTES.load(Relaxed);
    let actual = solve_min(black_box(cost));
    let used_bytes = BYTES.load(Relaxed) - bytes_before;

    assert_bijection(&actual, n, label);
    if require_finite {
        assert_all_finite_selected(cost, &actual, label);
    }
    let actual_cost = eval_min_f64(cost, &actual);
    let expected_cost = if use_bruteforce {
        brute_force_min(cost)
    } else {
        oracle_min_f64(cost, false)
    };
    assert!(
        actual_cost <= expected_cost + tol && actual_cost + tol >= expected_cost,
        "{label}: min cost mismatch: actual={actual_cost}, expected={expected_cost}, tol={tol}"
    );

    drop(actual);
    let live_after = LIVE.load(Relaxed);
    assert!(
        live_after <= live_before,
        "{label}: heap leak detected: live_before={live_before}, live_after={live_after}"
    );
    used_bytes
}

fn check_and_measure_max(
    weights: &[Vec<f32>],
    tol: f64,
    require_finite: bool,
    use_bruteforce: bool,
    label: &str,
) -> usize {
    let n = weights.len();
    let live_before = LIVE.load(Relaxed);
    let bytes_before = BYTES.load(Relaxed);
    let actual = solve_max(black_box(weights));
    let used_bytes = BYTES.load(Relaxed) - bytes_before;

    assert_bijection(&actual, n, label);
    if require_finite {
        assert_all_finite_selected(weights, &actual, label);
    }
    let actual_weight = eval_max_f64(weights, &actual);
    let expected_weight = if use_bruteforce {
        brute_force_max(weights)
    } else {
        -oracle_min_f64(weights, true)
    };
    assert!(
        actual_weight >= expected_weight - tol && actual_weight - tol <= expected_weight,
        "{label}: max weight mismatch: actual={actual_weight}, expected={expected_weight}, tol={tol}"
    );

    drop(actual);
    let live_after = LIVE.load(Relaxed);
    assert!(
        live_after <= live_before,
        "{label}: heap leak detected: live_before={live_before}, live_after={live_after}"
    );
    used_bytes
}

fn make_dyadic_matrix(rng: &mut SplitMix64, n: usize, include_negatives: bool) -> Vec<Vec<f32>> {
    let mut mat = Vec::with_capacity(n);
    for _ in 0..n {
        let mut row = Vec::with_capacity(n);
        for _ in 0..n {
            let v = if include_negatives {
                (rng.next_usize(257) as i32 - 128) as f32 * 0.25
            } else {
                rng.next_usize(129) as f32 * 0.25
            };
            row.push(v);
        }
        mat.push(row);
    }
    mat
}

fn make_nonfinite_matrix(rng: &mut SplitMix64, n: usize) -> Vec<Vec<f32>> {
    let mut perm: Vec<usize> = (0..n).collect();
    rng.shuffle(&mut perm);
    let mut mat = make_dyadic_matrix(rng, n, true);
    let bad = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
    for r in 0..n {
        for c in 0..n {
            if c != perm[r] && rng.next_usize(5) == 0 {
                mat[r][c] = bad[rng.next_usize(bad.len())];
            }
        }
        // Guarantee the planted permutation remains finite.
        mat[r][perm[r]] = (rng.next_usize(81) as i32 - 40) as f32 * 0.25;
    }
    mat
}

fn make_planted_matrix(rng: &mut SplitMix64, n: usize) -> (Vec<Vec<f32>>, Vec<usize>, f64) {
    let mut perm: Vec<usize> = (0..n).collect();
    rng.shuffle(&mut perm);
    let u: Vec<f32> = (0..n)
        .map(|_| (rng.next_usize(41) as i32 - 20) as f32 * 0.5)
        .collect();
    let v: Vec<f32> = (0..n)
        .map(|_| (rng.next_usize(41) as i32 - 20) as f32 * 0.5)
        .collect();
    let mut mat = vec![vec![0.0_f32; n]; n];
    let mut opt = 0.0_f64;
    for r in 0..n {
        for c in 0..n {
            let slack = if c == perm[r] {
                0.0_f32
            } else {
                (1 + rng.next_usize(40)) as f32 * 0.25
            };
            mat[r][c] = u[r] + v[c] + slack;
        }
        opt += f64::from(mat[r][perm[r]]);
    }
    (mat, perm, opt)
}

#[inline(never)]
fn run_pass(seed: u64) -> usize {
    let mut rng = SplitMix64(seed);
    let mut bytes = 0usize;

    // Empty and 1x1 edge cases.
    let empty: Vec<Vec<f32>> = Vec::new();
    bytes += check_and_measure_min(&empty, 1e-6, true, true, "empty_min");
    bytes += check_and_measure_max(&empty, 1e-6, true, true, "empty_max");
    let one = vec![vec![-3.5_f32]];
    bytes += check_and_measure_min(&one, 1e-6, true, true, "one_min");
    bytes += check_and_measure_max(&one, 1e-6, true, true, "one_max");

    // Small N=4..=7: exact brute-force permutation oracle across regimes.
    for n in 4..=7 {
        let nonneg = make_dyadic_matrix(&mut rng, n, false);
        bytes += check_and_measure_min(&nonneg, 1e-3, true, true, "small_nonneg_min");
        bytes += check_and_measure_max(&nonneg, 1e-3, true, true, "small_nonneg_max");

        let neg = make_dyadic_matrix(&mut rng, n, true);
        bytes += check_and_measure_min(&neg, 1e-3, true, true, "small_neg_min");
        bytes += check_and_measure_max(&neg, 1e-3, true, true, "small_neg_max");

        let ties = vec![vec![2.5_f32; n]; n];
        bytes += check_and_measure_min(&ties, 1e-3, true, true, "small_ties_min");
        bytes += check_and_measure_max(&ties, 1e-3, true, true, "small_ties_max");

        let nf = make_nonfinite_matrix(&mut rng, n);
        bytes += check_and_measure_min(&nf, 1e-3, true, true, "small_nonfinite_min");
        bytes += check_and_measure_max(&nf, 1e-3, true, true, "small_nonfinite_max");

        // Continuous non-dyadic f32 values.
        let mut cont = vec![vec![0.0_f32; n]; n];
        for r in 0..n {
            for c in 0..n {
                cont[r][c] = (rng.next_usize(10000) as f32) * 0.0031 - 15.5;
            }
        }
        bytes += check_and_measure_min(&cont, 1e-3, true, true, "small_cont_min");
        bytes += check_and_measure_max(&cont, 1e-3, true, true, "small_cont_max");
    }

    // Larger N=8..=64: f64 dual-feasible oracle + planted optimum + non-finite penalties.
    for &n in &[8usize, 12, 16, 24, 32, 48, 64] {
        let nonneg = make_dyadic_matrix(&mut rng, n, false);
        bytes += check_and_measure_min(&nonneg, 1e-3, true, false, "large_nonneg_min");
        bytes += check_and_measure_max(&nonneg, 1e-3, true, false, "large_nonneg_max");

        let neg = make_dyadic_matrix(&mut rng, n, true);
        bytes += check_and_measure_min(&neg, 1e-3, true, false, "large_neg_min");
        bytes += check_and_measure_max(&neg, 1e-3, true, false, "large_neg_max");

        // Heavy tie structure (all values in {-1.0, 0.0, 1.0}).
        let mut discrete = vec![vec![0.0_f32; n]; n];
        for r in 0..n {
            for c in 0..n {
                discrete[r][c] = (rng.next_usize(3) as i32 - 1) as f32;
            }
        }
        bytes += check_and_measure_min(&discrete, 1e-3, true, false, "large_ties_min");
        bytes += check_and_measure_max(&discrete, 1e-3, true, false, "large_ties_max");

        // Sparse NaN / +inf / -inf penalty enforcement.
        let nf = make_nonfinite_matrix(&mut rng, n);
        bytes += check_and_measure_min(&nf, 1e-3, true, false, "large_nonfinite_min");
        bytes += check_and_measure_max(&nf, 1e-3, true, false, "large_nonfinite_max");

        // Planted unique optimum.
        let (planted, expected_perm, expected_opt) = make_planted_matrix(&mut rng, n);
        let live_before = LIVE.load(Relaxed);
        let bytes_before = BYTES.load(Relaxed);
        let actual = solve_min(black_box(&planted));
        bytes += BYTES.load(Relaxed) - bytes_before;
        assert_eq!(actual, expected_perm, "planted optimum mismatch for n={n}");
        assert!(
            (eval_min_f64(&planted, &actual) - expected_opt).abs() <= 1e-3,
            "planted optimum cost mismatch for n={n}"
        );
        drop(actual);
        assert!(LIVE.load(Relaxed) <= live_before, "heap leak on planted n={n}");
    }

    // Extra continuous f32 case at N=24.
    let n = 24usize;
    let mut cont = vec![vec![0.0_f32; n]; n];
    for r in 0..n {
        for c in 0..n {
            cont[r][c] = (rng.next_usize(20000) as f32) * 0.0027 - 27.0;
        }
    }
    bytes += check_and_measure_min(&cont, 1e-2, true, false, "cont24_min");
    bytes += check_and_measure_max(&cont, 1e-2, true, false, "cont24_max");

    bytes
}

fn main() {
    let mut bytes = run_pass(0x7a1c_9e37_b512_4f01);
    bytes += run_pass(0xc3d2_a18f_6e45_09b7);
    println!("{{\"score\":{bytes}}}");
}
