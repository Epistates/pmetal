use super::*;
use pmetal_gguf::{GgufBuilder, quantize};

fn vals(len: usize, seed: f32) -> Vec<f32> {
    (0..len)
        .map(|i| ((i as f32) * 0.03125 + seed).sin())
        .collect()
}

#[test]
fn streams_stacked_3d_gguf_experts_with_exact_parity() {
    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().join("stacked_moe.gguf");
    let (n, h, m) = (4usize, 64usize, 32usize);
    let gate_q8 =
        quantize::quantize_tensor(&vals(n * m * h, 0.1), GgmlType::Q8_0, h, None).unwrap();
    let up_q8 = quantize::quantize_tensor(&vals(n * m * h, 1.3), GgmlType::Q8_0, h, None).unwrap();
    let down_q8 =
        quantize::quantize_tensor(&vals(n * h * m, 2.7), GgmlType::Q8_0, m, None).unwrap();
    let mut b = GgufBuilder::with_model("qwen3moe", "tiny-stacked");
    b.add_raw_tensor(
        "blk.0.ffn_gate_exps.weight",
        vec![n as u64, m as u64, h as u64],
        GgmlType::Q8_0,
        gate_q8.clone(),
    );
    b.add_raw_tensor(
        "blk.0.ffn_up_exps.weight",
        vec![n as u64, m as u64, h as u64],
        GgmlType::Q8_0,
        up_q8,
    );
    b.add_raw_tensor(
        "blk.0.ffn_down_exps.weight",
        vec![n as u64, h as u64, m as u64],
        GgmlType::Q8_0,
        down_q8,
    );
    b.write_file(&path).unwrap();

    assert!(gguf_file_has_streamable_experts(&path));
    let src = GgufExpertStreamSource::open(&path).unwrap();
    let stride = gate_q8.len() / n;
    let span2 = src.layer_index(0).unwrap().gate.expert_span(0, 2).unwrap();
    assert_eq!(
        src.read_span_bytes(&span2).unwrap(),
        &gate_q8[2 * stride..3 * stride]
    );
    let exp3 = pmetal_gguf::dequant::dequantize(
        &gate_q8[3 * stride..4 * stride],
        GgmlType::Q8_0,
        &[m as i32, h as i32],
    )
    .unwrap();
    let exp1 = pmetal_gguf::dequant::dequantize(
        &gate_q8[stride..2 * stride],
        GgmlType::Q8_0,
        &[m as i32, h as i32],
    )
    .unwrap();
    let loaded = src.load_active_experts(0, &[3, 1], Dtype::Float32).unwrap();
    loaded.gate.eval();
    let got = loaded.gate.as_slice::<f32>();
    assert_eq!(
        (&got[..m * h], &got[m * h..]),
        (exp3.as_slice(), exp1.as_slice())
    );
    let (gw, uw, dw) = src
        .load_active_layer_weights(0, &[1, 3], Dtype::Bfloat16, None)
        .unwrap();
    assert_eq!(
        (
            gw.weight_arr().shape(),
            uw.weight_arr().shape(),
            dw.weight_arr().shape()
        ),
        (
            &[2, h as i32, m as i32][..],
            &[2, h as i32, m as i32][..],
            &[2, m as i32, h as i32][..]
        ),
    );
}

#[test]
fn streams_per_expert_2d_gguf_experts_with_exact_parity() {
    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().join("split_moe.gguf");
    let (n, h, m) = (3usize, 32usize, 16usize);
    let mut b = GgufBuilder::with_model("mixtral", "tiny-split");
    let mut expected_e1 = Vec::new();
    for e in 0..n {
        let g = vals(m * h, e as f32 + 0.5);
        if e == 1 {
            expected_e1 = g.clone();
        }
        b.add_f32_tensor(
            format!("blk.2.ffn_gate.{e}.weight"),
            vec![m as u64, h as u64],
            g,
        );
        b.add_f32_tensor(
            format!("blk.2.ffn_up.{e}.weight"),
            vec![m as u64, h as u64],
            vals(m * h, e as f32 + 1.5),
        );
        b.add_f32_tensor(
            format!("blk.2.ffn_down.{e}.weight"),
            vec![h as u64, m as u64],
            vals(h * m, e as f32 + 2.5),
        );
    }
    b.write_file(&path).unwrap();
    assert!(gguf_file_has_streamable_experts(&path));
    let src = GgufExpertStreamSource::open(&path).unwrap();
    assert!(matches!(
        src.layer_index(2).unwrap().gate,
        ExpertStorageLayout::PerExpert2D { .. }
    ));
    let loaded = src.load_active_experts(2, &[1], Dtype::Float32).unwrap();
    loaded.gate.eval();
    assert_eq!(loaded.gate.as_slice::<f32>(), expected_e1.as_slice());

    let dense_path = dir.path().join("dense.gguf");
    let mut dense = GgufBuilder::with_model("llama", "dense");
    dense.add_f32_tensor("blk.0.ffn_gate.weight", vec![4, 4], vec![1.0; 16]);
    dense.write_file(&dense_path).unwrap();
    assert!(!gguf_file_has_streamable_experts(&dense_path));
}

#[test]
fn rejects_overflow_block_misalignment_and_out_of_bounds_spans() {
    assert!(matches!(
        compute_stacked_expert_stride(&[u64::MAX, 1024, 1024], GgmlType::F32, "g"),
        Err(GgufExpertStreamError::Overflow(_))
    ));
    assert!(matches!(
        compute_stacked_expert_stride(&[2, 16, 48], GgmlType::Q8_0, "g"),
        Err(GgufExpertStreamError::BlockAlignment { .. })
    ));
    assert!(matches!(
        checked_span_end(u64::MAX - 4, 16, u64::MAX),
        Err(GgufExpertStreamError::Overflow(_))
    ));
    assert!(matches!(
        checked_span_end(100, 50, 120),
        Err(GgufExpertStreamError::OutOfBounds { .. })
    ));
    let layout = ExpertStorageLayout::Stacked3D {
        base_offset: 64,
        num_experts: 2,
        expert_stride_bytes: 128,
        dtype: GgmlType::F32,
        expert_dims: [4, 8],
    };
    assert!(matches!(
        layout.expert_span(0, 2),
        Err(GgufExpertStreamError::ExpertOutOfRange { .. })
    ));
}

#[test]
fn streams_raw_packed_experts_without_dequantization() {
    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().join("packed_moe.gguf");
    let (n, h, m) = (2usize, 32usize, 16usize);
    let gate_q8 =
        quantize::quantize_tensor(&vals(n * m * h, 0.3), GgmlType::Q8_0, h, None).unwrap();
    let up_q8 = quantize::quantize_tensor(&vals(n * m * h, 0.7), GgmlType::Q8_0, h, None).unwrap();
    let down_q8 =
        quantize::quantize_tensor(&vals(n * h * m, 1.1), GgmlType::Q8_0, h, None).unwrap();
    // Make down shape [n, m, h] so h is divisible by Q8_0 block_size=32.
    let mut b = GgufBuilder::with_model("qwen3moe", "tiny-packed-stream");
    b.add_raw_tensor(
        "blk.0.ffn_gate_exps.weight",
        vec![n as u64, m as u64, h as u64],
        GgmlType::Q8_0,
        gate_q8.clone(),
    );
    b.add_raw_tensor(
        "blk.0.ffn_up_exps.weight",
        vec![n as u64, m as u64, h as u64],
        GgmlType::Q8_0,
        up_q8.clone(),
    );
    b.add_raw_tensor(
        "blk.0.ffn_down_exps.weight",
        vec![n as u64, m as u64, h as u64],
        GgmlType::Q8_0,
        down_q8.clone(),
    );
    b.write_file(&path).unwrap();

    let src = GgufExpertStreamSource::open(&path).unwrap();
    let packed = src.load_active_packed_experts(0, &[1]).unwrap();
    assert_eq!(packed.len(), 1);
    let stride = gate_q8.len() / n;
    assert_eq!(packed[0][0].ggml_type, GgmlType::Q8_0);
    assert_eq!(packed[0][0].raw_bytes, gate_q8[stride..]);
    assert_eq!(packed[0][1].raw_bytes, up_q8[stride..]);
    assert_eq!(packed[0][2].raw_bytes, down_q8[stride..]);
    assert!(packed[0][0].is_native_gguf_quant());
}
