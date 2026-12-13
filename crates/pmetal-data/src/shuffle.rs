//! Deterministic permutation helper shared across CPU-only and runtime datasets.

/// A permutation of `0..n` that depends only on `seed`.
///
/// Fisher-Yates over SplitMix64: written out rather than taken from `rand` so
/// an epoch's order is the same in every build, which a checkpoint taken mid
/// epoch relies on to resume where it stopped.
pub fn shuffled_indices(n: usize, seed: u64) -> Vec<usize> {
    let mut state = seed;
    let mut next = move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut indices: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        // Multiply-shift range reduction: uniform up to 2^-64 * n.
        let j = ((u128::from(next()) * (i as u128 + 1)) >> 64) as usize;
        indices.swap(i, j);
    }
    indices
}
