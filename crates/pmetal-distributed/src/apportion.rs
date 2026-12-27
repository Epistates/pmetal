//! Splitting a whole number in proportion to weights.
//!
//! Experts over nodes and layers over nodes are the same problem: divide
//! `total` indivisible items in proportion to each node's weight (its memory,
//! say), so that every item is assigned exactly once and nobody is more than
//! one item from their fair share. Rounding each share on its own does not do
//! that, since many shares can round up at once, and handing the last node
//! "whatever is left" then over-allocates it.

/// Split `total` into whole parts proportional to `weights` that sum to
/// `total` (the largest-remainder method).
///
/// Each part is its exact share rounded down, and the items left over go one
/// each to the largest fractional remainders, the lower index on a tie.
/// Zero-weight entries get zero. If every weight is zero the items are shared
/// evenly instead, as if all were equal.
///
/// Arithmetic is exact (128-bit integers), so the result is reproducible on
/// every rank, which placement requires.
pub fn largest_remainder(total: usize, weights: &[u64]) -> Vec<usize> {
    let n = weights.len();
    if n == 0 {
        return Vec::new();
    }
    let sum: u128 = weights.iter().map(|&w| u128::from(w)).sum();
    if sum == 0 {
        let base = total / n;
        let extra = total % n;
        let mut parts = Vec::with_capacity(n);
        for i in 0..n {
            parts.push(base + usize::from(i < extra));
        }
        return parts;
    }

    let total_u128 = total as u128;
    let rem = |w: u64| -> u128 {
        if w == 0 {
            0
        } else {
            (total_u128 * u128::from(w)) % sum
        }
    };

    let mut parts = Vec::with_capacity(n);
    let mut assigned = 0usize;
    let mut min_rem = u128::MAX;
    let mut max_rem = 0u128;
    for &w in weights {
        let exact = total_u128 * u128::from(w);
        let q = (exact / sum) as usize;
        let r = exact % sum;
        parts.push(q);
        assigned += q;
        if r < min_rem {
            min_rem = r;
        }
        if r > max_rem {
            max_rem = r;
        }
    }

    // Fewer items are left over than there are recipients, since each part
    // lost less than one item to rounding down.
    let leftover = total - assigned;
    if leftover == 0 {
        return parts;
    }

    // Find the exact remainder cutoff without allocating auxiliary vectors.
    let (mut lo, mut hi) = if leftover == 1 {
        (max_rem, max_rem)
    } else {
        (min_rem, max_rem)
    };
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let mut gt = 0usize;
        let mut eq = 0usize;
        for &w in weights {
            let r = rem(w);
            if r > mid {
                gt += 1;
            } else if r == mid {
                eq += 1;
            }
        }
        if gt >= leftover {
            lo = mid + 1;
        } else if gt + eq >= leftover {
            lo = mid;
            hi = mid;
        } else {
            hi = mid - 1;
        }
    }

    let threshold = lo;
    let mut gt_count = 0usize;
    for (i, &w) in weights.iter().enumerate() {
        if rem(w) > threshold {
            parts[i] += 1;
            gt_count += 1;
        }
    }
    let mut need = leftover - gt_count;
    if need > 0 {
        for (i, &w) in weights.iter().enumerate() {
            if rem(w) == threshold {
                parts[i] += 1;
                need -= 1;
                if need == 0 {
                    break;
                }
            }
        }
    }
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_sum_to_the_total_and_follow_the_weights() {
        for total in [0usize, 1, 2, 3, 5, 10, 32, 100, 1001] {
            for weights in [
                vec![1u64],
                vec![1, 1],
                vec![1; 6],
                vec![3, 3, 3, 3],
                vec![10, 10, 1],
                vec![0, 4, 0, 4],
                vec![48, 16],
                vec![u64::MAX, u64::MAX / 3],
            ] {
                let parts = largest_remainder(total, &weights);
                assert_eq!(
                    parts.iter().sum::<usize>(),
                    total,
                    "{total} over {weights:?}"
                );
                let sum: f64 = weights.iter().map(|&w| w as f64).sum();
                for (i, (&p, &w)) in parts.iter().zip(&weights).enumerate() {
                    let fair = total as f64 * w as f64 / sum;
                    assert!(
                        (p as f64 - fair).abs() < 1.0 + 1e-9,
                        "{total} over {weights:?}: part {i} is {p}, fair share {fair}"
                    );
                    if w == 0 {
                        assert_eq!(p, 0);
                    }
                }
            }
        }
    }

    #[test]
    fn ties_go_to_the_lower_index_and_zero_weights_share_evenly() {
        assert_eq!(largest_remainder(3, &[1; 6]), vec![1, 1, 1, 0, 0, 0]);
        assert_eq!(largest_remainder(7, &[0, 0, 0]), vec![3, 2, 2]);
        assert_eq!(largest_remainder(5, &[]), Vec::<usize>::new());
    }
}
