//! Pure-`std` Hungarian algorithm (Kuhn-Munkres / Jonker-Volgenant style)
//! for square assignment problems.

/// Solve a square minimum-cost linear assignment problem in `O(N³)` time.
///
/// Returns `assignment[row] = col`. Non-finite costs (`NaN`, `±inf`) are
/// mapped to a large finite penalty (`1e30`) so the solver always terminates.
///
/// # Panics
///
/// Panics if `cost` is not square.
pub fn hungarian(cost: &[Vec<f32>]) -> Vec<usize> {
    let n = cost.len();
    if n == 0 {
        return Vec::new();
    }
    assert!(
        cost.iter().all(|r| r.len() == n),
        "cost matrix must be square"
    );

    // Use one-based indexing common in textbook formulations.
    let inf = f32::INFINITY;
    let mut u = vec![0.0_f32; n + 1];
    let mut v = vec![0.0_f32; n + 1];
    let mut p = vec![0_usize; n + 1]; // p[j] = row assigned to col j
    let mut way = vec![0_usize; n + 1];

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0_usize;
        let mut minv = vec![inf; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = inf;
            let mut j1 = 0_usize;
            for j in 1..=n {
                if !used[j] {
                    let c = cost[i0 - 1][j - 1];
                    let cur = if c.is_finite() {
                        c - u[i0] - v[j]
                    } else {
                        // Treat NaN / non-finite costs as large finite penalties
                        // so the inner loop always makes progress and terminates.
                        1.0e30_f32
                    };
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
            if j1 == 0 {
                break;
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

    let mut assignment = vec![0_usize; n];
    for j in 1..=n {
        if p[j] != 0 {
            assignment[p[j] - 1] = j - 1;
        }
    }
    assignment
}

/// Solve a square maximum-weight linear assignment problem in `O(N³)` time.
///
/// Returns `assignment[row] = col` maximizing the sum of selected weights.
/// Non-finite weights are penalized so they are avoided whenever a finite
/// assignment exists.
///
/// # Panics
///
/// Panics if `weights` is not square.
pub fn hungarian_max_weight(weights: &[Vec<f32>]) -> Vec<usize> {
    let n = weights.len();
    assert!(
        weights.iter().all(|r| r.len() == n),
        "weight matrix must be square"
    );
    let cost: Vec<Vec<f32>> = weights
        .iter()
        .map(|row| {
            row.iter()
                .map(|&w| if w.is_finite() { -w } else { f32::INFINITY })
                .collect()
        })
        .collect();
    hungarian(&cost)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hungarian_empty_and_identity() {
        assert_eq!(hungarian(&[]), Vec::<usize>::new());
        let n = 4;
        let mut cost = vec![vec![10.0_f32; n]; n];
        for (i, row) in cost.iter_mut().enumerate().take(n) {
            row[i] = 0.0;
        }
        assert_eq!(hungarian(&cost), vec![0, 1, 2, 3]);
    }

    #[test]
    fn hungarian_swap_and_three_cycle() {
        let cost = vec![vec![5.0_f32, 0.0], vec![0.0, 5.0]];
        assert_eq!(hungarian(&cost), vec![1, 0]);

        let cycle_cost = vec![
            vec![1.0_f32, -1.0, 1.0],
            vec![1.0, 1.0, -1.0],
            vec![-1.0, 1.0, 1.0],
        ];
        assert_eq!(hungarian(&cycle_cost), vec![1, 2, 0]);
        let cycle_weights = vec![
            vec![-1.0_f32, 1.0, -1.0],
            vec![-1.0, -1.0, 1.0],
            vec![1.0, -1.0, -1.0],
        ];
        assert_eq!(hungarian_max_weight(&cycle_weights), vec![1, 2, 0]);
    }

    #[test]
    fn hungarian_handles_non_finite_costs() {
        let cost = vec![
            vec![f32::NAN, 1.0_f32, 5.0],
            vec![1.0, f32::INFINITY, 5.0],
            vec![5.0, 5.0, 0.0],
        ];
        let a = hungarian(&cost);
        assert_eq!(a, vec![1, 0, 2]);
    }

    #[test]
    #[should_panic(expected = "square")]
    fn hungarian_rejects_ragged_matrix() {
        let _ = hungarian(&[vec![1.0, 2.0], vec![3.0]]);
    }
}
