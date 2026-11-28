use pmetal_gguf::GgmlType;
use pmetal_gguf::dequant::dequantize;
use pmetal_gguf::imatrix::IMatrix;
use pmetal_gguf::quantize::quantize_tensor;

#[test]
fn imatrix_dat_and_gguf_roundtrip_preserve_importance() {
    let dir = tempfile::tempdir().expect("tempdir");

    let mut original = IMatrix::new();
    original.dataset_name = Some("calibration.txt".to_string());
    original.last_chunk = Some(8);
    original.chunk_size = Some(256);
    original.insert_measured(
        "blk.0.attn_q.weight".to_string(),
        vec![0.25, 1.5, 4.0, 9.0],
        vec![512.0],
    );
    original.insert_measured(
        "blk.0.ffn_gate_exps.weight".to_string(),
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        vec![100.0, 200.0],
    );

    // Legacy .dat round-trip
    let dat_path = dir.path().join("calib.dat");
    original.save(&dat_path).expect("save legacy .dat imatrix");
    let loaded_dat = IMatrix::load(&dat_path).expect("load legacy .dat imatrix");
    assert_eq!(loaded_dat.len(), original.len());
    assert_eq!(
        loaded_dat.importance("blk.0.attn_q.weight"),
        original.importance("blk.0.attn_q.weight")
    );
    assert_eq!(loaded_dat.dataset_name, original.dataset_name);
    assert_eq!(loaded_dat.last_chunk, original.last_chunk);

    // Modern GGUF round-trip (dense + MoE per-expert counts)
    let gguf_path = dir.path().join("calib.gguf");
    original.save_gguf(&gguf_path).expect("save GGUF imatrix");
    let loaded_gguf = IMatrix::load(&gguf_path).expect("load GGUF imatrix");
    assert_eq!(loaded_gguf.len(), 2);
    assert_eq!(
        loaded_gguf.importance("blk.0.attn_q.weight"),
        Some(vec![0.25, 1.5, 4.0, 9.0])
    );
    assert_eq!(
        loaded_gguf.importance("blk.0.ffn_gate_exps.weight"),
        Some(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    );
    assert_eq!(
        loaded_gguf.counts["blk.0.ffn_gate_exps.weight"],
        vec![100.0, 200.0]
    );
    assert_eq!(loaded_gguf.chunk_size, Some(256));
    assert_eq!(loaded_gguf.last_chunk, Some(8));
    assert_eq!(loaded_gguf.dataset_name.as_deref(), Some("calibration.txt"));
}

#[test]
fn imatrix_weighted_quantization_reduces_weighted_error() {
    // 4 rows x 256 columns (one Q4_K super-block per row).
    // Give the first 32 columns 100x higher importance than the remaining columns,
    // with outliers in the low-importance tail so unweighted quantization stretches
    // block scales away from the important channels.
    let rows = 4usize;
    let cols = 256usize;
    let mut weights = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let phase = (r * 37 + c * 13) as f32 * 0.17;
            weights[r * cols + c] = if c < 32 {
                0.35 * phase.sin()
            } else {
                2.5 * phase.cos()
            };
        }
    }

    let mut importance = vec![0.01f32; cols];
    for slot in &mut importance[..32] {
        *slot = 100.0;
    }

    let mut imatrix = IMatrix::new();
    imatrix.insert_measured("w".to_string(), importance.clone(), vec![1024.0]);
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("quant.gguf");
    imatrix.save_gguf(&path).expect("save imatrix");
    let loaded = IMatrix::load(&path).expect("load imatrix");
    let loaded_imp = loaded.importance("w").expect("importance vector");

    let plain_bytes = quantize_tensor(&weights, GgmlType::Q4K, cols, None).expect("plain Q4_K");
    let weighted_bytes =
        quantize_tensor(&weights, GgmlType::Q4K, cols, Some(&loaded_imp)).expect("imatrix Q4_K");

    let plain = dequantize(&plain_bytes, GgmlType::Q4K, &[rows as i32, cols as i32]).unwrap();
    let weighted = dequantize(&weighted_bytes, GgmlType::Q4K, &[rows as i32, cols as i32]).unwrap();

    let weighted_mse = |recon: &[f32]| -> f64 {
        let mut sum = 0.0f64;
        for r in 0..rows {
            for c in 0..cols {
                let diff = f64::from(weights[r * cols + c] - recon[r * cols + c]);
                sum += f64::from(importance[c]) * diff * diff;
            }
        }
        sum / (rows * cols) as f64
    };

    let err_plain = weighted_mse(&plain);
    let err_weighted = weighted_mse(&weighted);
    assert!(
        err_weighted < err_plain,
        "expected imatrix-weighted Q4_K MSE ({err_weighted:.6}) < plain MSE ({err_plain:.6})"
    );
}
