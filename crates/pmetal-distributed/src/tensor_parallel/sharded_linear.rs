//! Distributed linear layer operations for tensor parallelism.
//!
//! Implements the two fundamental distributed linear patterns of Shoeybi et al. (2019):
//!
//! - **AllToSharded**: Column-parallel. Weight `[output/N, input]`.
//!   Forward: `sum_gradients` → local matmul → sharded output.
//!
//! - **ShardedToAll**: Row-parallel. Weight `[output, input/N]`.
//!   Forward: local matmul → `all_sum` → replicated output.
//!
//! # Reference
//!
//! MLX distributed linear layers:
//! - `AllToShardedLinear` in `mlx/nn/layers/distributed.py`
//! - `ShardedToAllLinear` in `mlx/nn/layers/distributed.py`

use crate::mlx_dist::group::DistributedGroup;
use crate::mlx_dist::ops;
use pmetal_runtime::compat::{Array, Exception};

/// Forward pass for a column-sharded linear layer (AllToSharded).
///
/// Each rank holds weight `[output_dims/N, input_dims]`. The input `x`
/// is replicated across all ranks. Each rank computes its local slice
/// of the output independently — no communication needed in forward.
///
/// In the backward pass the gradient of `x` is summed over the ranks
/// ([`ops::sum_gradients`]), since each rank only sees the part of it that
/// flows through its own shard of the weights.
///
/// # Arguments
///
/// * `x` — Input tensor `[..., input_dims]`, replicated on all ranks
/// * `weight` — Local weight shard `[output_dims/N, input_dims]`
/// * `bias` — Optional local bias shard `[output_dims/N]`
/// * `group` — Communication group
///
/// # Returns
///
/// Output tensor `[..., output_dims/N]` (sharded across ranks).
pub fn all_to_sharded_forward(
    x: &Array,
    weight: &Array,
    bias: Option<&Array>,
    group: &DistributedGroup,
) -> Result<Array, Exception> {
    // Every rank's shard sees all of `x`, so `x`'s gradient is the sum of the
    // gradients the ranks compute from their shards: identity here, an
    // all-reduce of the cotangent in backward. Nothing is sent in forward.
    let x_barrier = ops::sum_gradients(x, Some(group))?;

    // Local matmul: x_barrier @ weight.T
    let wt = weight.t();
    let mut out = x_barrier.matmul(&wt);

    // Add bias if present.
    if let Some(b) = bias {
        out = out.add(b);
    }

    Ok(out)
}

/// Forward pass for a row-sharded linear layer (ShardedToAll).
///
/// Each rank holds weight `[output_dims, input_dims/N]`. The input `x`
/// is sharded across ranks (each rank holds `[..., input_dims/N]`).
/// After local matmul, `all_sum` reduces the partial results to produce
/// the full replicated output.
///
/// # Arguments
///
/// * `x` — Input tensor `[..., input_dims/N]`, sharded across ranks
/// * `weight` — Local weight shard `[output_dims, input_dims/N]`
/// * `bias` — Optional bias `[output_dims]` (replicated, added only on one operation)
/// * `group` — Communication group
///
/// # Returns
///
/// Output tensor `[..., output_dims]` (replicated across all ranks).
pub fn sharded_to_all_forward(
    x: &Array,
    weight: &Array,
    bias: Option<&Array>,
    group: &DistributedGroup,
) -> Result<Array, Exception> {
    // Local matmul: x @ weight.T (partial result).
    let wt = weight.t();
    let partial = x.matmul(&wt);

    // All-sum: reduce partial results across all ranks.
    let mut out = ops::all_sum(&partial, Some(group))?;

    // Add bias (replicated — same on all ranks).
    if let Some(b) = bias {
        out = out.add(b);
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_to_sharded_and_sharded_to_all_match_dense_linear_on_single_rank() {
        let group = DistributedGroup::init(false)
            .expect("single-rank DistributedGroup should initialize when MLX is available");
        assert_eq!(group.size(), 1);

        // x: [2, 3], weight: [4, 3], bias: [4]
        let x_vals = [1.0f32, -2.0, 0.5, 0.25, 3.0, -1.5];
        let w_vals = [
            0.5f32, 1.0, -0.5, // row 0
            -1.0, 0.25, 2.0, // row 1
            0.75, -0.5, 1.5, // row 2
            2.0, 0.0, -1.0, // row 3
        ];
        let b_vals = [0.1f32, -0.2, 0.3, -0.4];

        let x = Array::from_f32_slice(&x_vals, &[2, 3]);
        let w = Array::from_f32_slice(&w_vals, &[4, 3]);
        let b = Array::from_f32_slice(&b_vals, &[4]);

        let mut expected_no_bias = [0.0f32; 8];
        let mut expected_with_bias = [0.0f32; 8];
        for row in 0..2 {
            for out_c in 0..4 {
                let mut acc = 0.0f32;
                for k in 0..3 {
                    acc += x_vals[row * 3 + k] * w_vals[out_c * 3 + k];
                }
                expected_no_bias[row * 4 + out_c] = acc;
                expected_with_bias[row * 4 + out_c] = acc + b_vals[out_c];
            }
        }

        let mut a2s = all_to_sharded_forward(&x, &w, None, &group).unwrap();
        let a2s_vals = a2s.to_f32_vec(8).unwrap();
        for (got, want) in a2s_vals.iter().zip(&expected_no_bias) {
            assert!((got - want).abs() < 1e-5, "a2s no bias: {got} vs {want}");
        }

        let mut a2s_b = all_to_sharded_forward(&x, &w, Some(&b), &group).unwrap();
        let a2s_b_vals = a2s_b.to_f32_vec(8).unwrap();
        for (got, want) in a2s_b_vals.iter().zip(&expected_with_bias) {
            assert!((got - want).abs() < 1e-5, "a2s bias: {got} vs {want}");
        }

        let mut s2a = sharded_to_all_forward(&x, &w, None, &group).unwrap();
        let s2a_vals = s2a.to_f32_vec(8).unwrap();
        for (got, want) in s2a_vals.iter().zip(&expected_no_bias) {
            assert!((got - want).abs() < 1e-5, "s2a no bias: {got} vs {want}");
        }

        let mut s2a_b = sharded_to_all_forward(&x, &w, Some(&b), &group).unwrap();
        let s2a_b_vals = s2a_b.to_f32_vec(8).unwrap();
        for (got, want) in s2a_b_vals.iter().zip(&expected_with_bias) {
            assert!((got - want).abs() < 1e-5, "s2a bias: {got} vs {want}");
        }
    }
}
