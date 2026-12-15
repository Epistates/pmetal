//! Regression test ensuring depthwise and standard `conv1d` lower to a single
//! MLX primitive node (rather than decomposing into per-channel loops) and
//! produce numerically exact outputs.

use pmetal_runtime::InlineArray;
use pmetal_runtime::compat::Dtype;
use pmetal_runtime::inline_array::graph_desc_count;

#[test]
fn depthwise_and_standard_conv1d_stay_single_op_and_exact() {
    let ck = 4i32;

    // Large-channel depthwise conv1d (groups == channels, Qwen3.5 GDN shape):
    // must remain O(1) graph nodes (not decomposed per channel/group).
    let cd = 6144i32;
    let input = InlineArray::ones(&[1, ck, cd], Dtype::Bfloat16.as_i32());
    let weight = InlineArray::ones(&[cd, ck, 1], Dtype::Bfloat16.as_i32());
    input.eval();
    weight.eval();
    let output = input.conv1d(&weight, 1, 0, 1, cd);
    let large_depthwise_nodes = graph_desc_count(&output);
    assert!(
        large_depthwise_nodes <= 4,
        "depthwise conv1d with groups={cd} should stay O(1) nodes, got {large_depthwise_nodes}"
    );
    assert_eq!(output.shape(), &[1, 1, cd]);

    // Numerical check on depthwise conv1d: input [1, 4, 2], weight [2, 4, 1].
    // Channel 0: 1*1 + 2*2 + 3*3 + 4*4 = 30
    // Channel 1: 5*0.5 + 6*0.5 + 7*0.5 + 8*0.5 = 13
    let x = InlineArray::from_f32_slice(&[1.0, 5.0, 2.0, 6.0, 3.0, 7.0, 4.0, 8.0], &[1, 4, 2]);
    let w = InlineArray::from_f32_slice(&[1.0, 2.0, 3.0, 4.0, 0.5, 0.5, 0.5, 0.5], &[2, 4, 1]);
    let mut y = x.conv1d(&w, 1, 0, 1, 2);
    assert_eq!(
        graph_desc_count(&y),
        large_depthwise_nodes,
        "graph node count must be independent of group count"
    );
    let vals = y.to_f32_vec(2).unwrap();
    assert!((vals[0] - 30.0).abs() < 1e-4, "ch0={}", vals[0]);
    assert!((vals[1] - 13.0).abs() < 1e-4, "ch1={}", vals[1]);

    // Standard conv1d (groups == 1) also stays O(1) nodes and sums all
    // input channels * kernel width.
    let x3 = InlineArray::ones(&[1, ck, 8], Dtype::Float32.as_i32());
    let w3 = InlineArray::ones(&[4, ck, 8], Dtype::Float32.as_i32());
    x3.eval();
    w3.eval();
    let mut y3 = x3.conv1d(&w3, 1, 0, 1, 1);
    assert!(
        graph_desc_count(&y3) <= 4,
        "standard conv1d should stay O(1) nodes, got {}",
        graph_desc_count(&y3)
    );
    assert_eq!(y3.shape(), &[1, 1, 4]);
    let vals3 = y3.to_f32_vec(4).unwrap();
    assert!(
        vals3.iter().all(|&v| (v - 32.0).abs() < 1e-4),
        "expected all 32.0, got {vals3:?}"
    );

    // 3D convolution (NDHWC [1, 2, 2, 2, 1], weight [1, 2, 2, 2, 1] -> [1, 1, 1, 1, 1]).
    // Values 1..=8 summed with all-ones kernel = 36.
    let x4 =
        InlineArray::from_f32_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[1, 2, 2, 2, 1]);
    let w4 = InlineArray::ones(&[1, 2, 2, 2, 1], Dtype::Float32.as_i32());
    x4.eval();
    w4.eval();
    let mut y4 = x4.conv3d(&w4, [1, 1, 1], [0, 0, 0], [1, 1, 1], 1);
    assert!(
        graph_desc_count(&y4) <= 4,
        "conv3d should stay O(1) nodes, got {}",
        graph_desc_count(&y4)
    );
    assert_eq!(y4.shape(), &[1, 1, 1, 1, 1]);
    let vals4 = y4.to_f32_vec(1).unwrap();
    assert!((vals4[0] - 36.0).abs() < 1e-4, "conv3d got {}", vals4[0]);
}
