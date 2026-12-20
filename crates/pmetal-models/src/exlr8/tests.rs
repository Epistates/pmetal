use super::*;
use pmetal_runtime::compat::{Array, Dtype};
use pmetal_runtime::exlr8_kernel::{Exlr8Version, exlr8_payload_sha256};
use pmetal_runtime::exlr8_kernel::{exlr8_dequant_cpu_f64, exlr8_gemv_cpu_f64};
use safetensors::serialize;
use safetensors::tensor::{Dtype as StDtype, TensorView};
use std::collections::{BTreeMap, HashMap};

fn test_signal(len: usize, offset: f32) -> Vec<f32> {
    (0..len)
        .map(|i| ((i as f32) * 0.31 + offset).sin() * 0.75 + ((i % 7) as f32 - 3.0) * 0.08)
        .collect()
}

#[test]
#[serial_test::serial]
fn exlr8_v2_and_v4_safetensors_roundtrip_and_linear_forward_parity() {
    for version in [Exlr8Version::V2, Exlr8Version::V4] {
        let out_features = 16usize;
        let in_features = 64usize;
        let group_size = 32usize;
        let weights = test_signal(out_features * in_features, 0.2);
        let bias = test_signal(out_features, 1.1);

        let payload = Exlr8LayerPayload::from_dense_f32(
            "model.layers.0.self_attn.q_proj",
            version,
            &weights,
            out_features,
            in_features,
            group_size,
            None,
            Some(bias.clone()),
        )
        .expect("quantize layer payload");

        let dir = tempfile::tempdir().unwrap();
        let path = dir
            .path()
            .join(format!("exlr8_v{}.safetensors", version.as_u8()));
        write_exlr8_safetensors(&path, version, std::slice::from_ref(&payload))
            .expect("write safetensors");

        // Header-only read validates metadata without materializing weights.
        let header = Exlr8Header::read_from_file(&path).expect("read header");
        assert_eq!(header.version, version);
        assert_eq!(header.format, EXLR8_META_FORMAT_VALUE);
        assert!(
            header
                .layers
                .contains_key("model.layers.0.self_attn.q_proj")
        );

        // Full validated checkpoint load + Exlr8Linear execution.
        let ckpt = Exlr8Checkpoint::open(&path).expect("open validated checkpoint");
        let linear = ckpt
            .load_linear("model.layers.0.self_attn.q_proj", Dtype::Float32)
            .expect("load Exlr8Linear");

        let scales_f64: Vec<f64> = payload.scales.iter().map(|&v| f64::from(v)).collect();
        let cb_f64: Vec<f64> = payload.codebook.iter().map(|&v| f64::from(v)).collect();
        let expected_w = exlr8_dequant_cpu_f64(
            version,
            &payload.packed,
            &scales_f64,
            &cb_f64,
            out_features,
            in_features,
            group_size,
        )
        .unwrap();
        let mut got_w = linear.dequantize().expect("dequantize");
        let got_w_vals = got_w.to_f32_vec(out_features * in_features).unwrap();
        for (a, b) in got_w_vals.iter().zip(expected_w.iter()) {
            assert!((f64::from(*a) - *b).abs() < 1e-5);
        }

        // 3D batch `[2, 3, in_features]` forward parity including bias.
        let x_host = test_signal(2 * 3 * in_features, -0.4);
        let x_f64: Vec<f64> = x_host.iter().map(|&v| f64::from(v)).collect();
        let expected_y = exlr8_gemv_cpu_f64(
            version,
            &x_f64,
            6,
            &payload.packed,
            &scales_f64,
            &cb_f64,
            out_features,
            in_features,
            group_size,
        )
        .unwrap();
        let x_arr = Array::from_f32_slice(&x_host, &[2, 3, in_features as i32]);
        let mut y = linear.forward(&x_arr).expect("forward");
        assert_eq!(y.shape(), &[2, 3, out_features as i32]);
        let y_vals = y.to_f32_vec(6 * out_features).unwrap();
        for token in 0..6 {
            for row in 0..out_features {
                let want = expected_y[token * out_features + row] + f64::from(bias[row]);
                let got = f64::from(y_vals[token * out_features + row]);
                assert!(
                    (got - want).abs() < 1e-4,
                    "v{} token={token} row={row}: got={got} want={want}",
                    version.as_u8()
                );
            }
        }
    }
}

#[test]
fn fail_closed_rejects_corrupt_header_version_shape_nan_and_checksum() {
    // 1) Corrupt non-safetensors bytes.
    assert!(matches!(
        Exlr8Checkpoint::from_bytes(b"not-a-safetensors-file".to_vec()),
        Err(Exlr8Error::SafeTensors(_))
    ));

    // Build a valid v4 baseline file for mutation testing.
    let weights = test_signal(8 * 32, 0.5);
    let payload = Exlr8LayerPayload::from_dense_f32(
        "proj",
        Exlr8Version::V4,
        &weights,
        8,
        32,
        16,
        None,
        None,
    )
    .unwrap();
    let valid_bytes =
        serialize_exlr8_safetensors(Exlr8Version::V4, std::slice::from_ref(&payload)).unwrap();

    // 2) Bit-flip in tensor payload MUST trip ChecksumMismatch!
    let mut tampered = valid_bytes.clone();
    let last = tampered.len() - 1;
    tampered[last] ^= 0x80;
    assert!(matches!(
        Exlr8Checkpoint::from_bytes(tampered),
        Err(Exlr8Error::ChecksumMismatch { .. })
    ));

    // 3) Unsupported version "3" in header MUST trip UnsupportedVersion.
    let bad_ver_meta = HashMap::from([
        (
            EXLR8_META_FORMAT_KEY.to_string(),
            EXLR8_META_FORMAT_VALUE.to_string(),
        ),
        (EXLR8_META_VERSION_KEY.to_string(), "3".to_string()),
        (EXLR8_META_MANIFEST_KEY.to_string(), "{}".to_string()),
    ]);
    let dummy = [0u8; 4];
    let tv = TensorView::new(StDtype::U32, vec![1], &dummy).unwrap();
    let bad_ver_bytes = serialize([("x", tv)], Some(bad_ver_meta)).unwrap();
    assert!(matches!(
        Exlr8Header::read_from_bytes(&bad_ver_bytes),
        Err(Exlr8Error::UnsupportedVersion(_))
    ));

    // 4) Wrong format tag MUST trip InvalidHeader.
    let bad_fmt_meta = HashMap::from([
        (EXLR8_META_FORMAT_KEY.to_string(), "gguf".to_string()),
        (EXLR8_META_VERSION_KEY.to_string(), "4".to_string()),
        (EXLR8_META_MANIFEST_KEY.to_string(), "{}".to_string()),
    ]);
    let tv2 = TensorView::new(StDtype::U32, vec![1], &dummy).unwrap();
    let bad_fmt_bytes = serialize([("x", tv2)], Some(bad_fmt_meta)).unwrap();
    assert!(matches!(
        Exlr8Header::read_from_bytes(&bad_fmt_bytes),
        Err(Exlr8Error::InvalidHeader(_))
    ));

    // 5) NaN payload even with a recomputed valid SHA-256 MUST trip NonFinitePayload.
    let packed_bytes: Vec<u8> = payload
        .packed
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let mut nan_scales = payload.scales.clone();
    nan_scales[0] = f32::NAN;
    let scales_bytes: Vec<u8> = nan_scales.iter().flat_map(|s| s.to_le_bytes()).collect();
    let cb_bytes: Vec<u8> = payload
        .codebook
        .iter()
        .flat_map(|c| c.to_le_bytes())
        .collect();
    let sha = exlr8_payload_sha256(
        Exlr8Version::V4,
        8,
        32,
        16,
        &packed_bytes,
        &scales_bytes,
        &cb_bytes,
        None,
    );
    let manifest = BTreeMap::from([(
        "proj".to_string(),
        Exlr8LayerMeta {
            version: 4,
            out_features: 8,
            in_features: 32,
            group_size: 16,
            has_bias: false,
            sha256: sha,
        },
    )]);
    let nan_meta = HashMap::from([
        (
            EXLR8_META_FORMAT_KEY.to_string(),
            EXLR8_META_FORMAT_VALUE.to_string(),
        ),
        (EXLR8_META_VERSION_KEY.to_string(), "4".to_string()),
        (
            EXLR8_META_MANIFEST_KEY.to_string(),
            serde_json::to_string(&manifest).unwrap(),
        ),
    ]);
    let nan_bytes = serialize(
        [
            (
                "proj.packed",
                TensorView::new(StDtype::U32, vec![8, 4], &packed_bytes).unwrap(),
            ),
            (
                "proj.scales",
                TensorView::new(StDtype::F32, vec![8, 2], &scales_bytes).unwrap(),
            ),
            (
                "proj.codebook",
                TensorView::new(StDtype::F32, vec![256], &cb_bytes).unwrap(),
            ),
        ],
        Some(nan_meta.clone()),
    )
    .unwrap();
    assert!(matches!(
        Exlr8Checkpoint::from_bytes(nan_bytes),
        Err(Exlr8Error::NonFinitePayload { .. })
    ));

    // 6) Missing required tensor MUST trip MissingTensor.
    let missing_bytes = serialize(
        [
            (
                "proj.packed",
                TensorView::new(StDtype::U32, vec![8, 4], &packed_bytes).unwrap(),
            ),
            (
                "proj.codebook",
                TensorView::new(StDtype::F32, vec![256], &cb_bytes).unwrap(),
            ),
        ],
        Some(nan_meta.clone()),
    )
    .unwrap();
    assert!(matches!(
        Exlr8Checkpoint::from_bytes(missing_bytes),
        Err(Exlr8Error::MissingTensor(_))
    ));

    // 7) Wrong dtype for packed tensor (F32 instead of U32) MUST trip InvalidDtype.
    let clean_scales_bytes: Vec<u8> = payload
        .scales
        .iter()
        .flat_map(|s| s.to_le_bytes())
        .collect();
    let bad_dtype_bytes = serialize(
        [
            (
                "proj.packed",
                TensorView::new(StDtype::F32, vec![8, 4], &packed_bytes).unwrap(),
            ),
            (
                "proj.scales",
                TensorView::new(StDtype::F32, vec![8, 2], &clean_scales_bytes).unwrap(),
            ),
            (
                "proj.codebook",
                TensorView::new(StDtype::F32, vec![256], &cb_bytes).unwrap(),
            ),
        ],
        Some(nan_meta.clone()),
    )
    .unwrap();
    assert!(matches!(
        Exlr8Checkpoint::from_bytes(bad_dtype_bytes),
        Err(Exlr8Error::InvalidDtype { .. })
    ));

    // 8) Wrong shape for scales tensor MUST trip InvalidShape.
    let bad_shape_bytes = serialize(
        [
            (
                "proj.packed",
                TensorView::new(StDtype::U32, vec![8, 4], &packed_bytes).unwrap(),
            ),
            (
                "proj.scales",
                TensorView::new(StDtype::F32, vec![4, 4], &clean_scales_bytes).unwrap(),
            ),
            (
                "proj.codebook",
                TensorView::new(StDtype::F32, vec![256], &cb_bytes).unwrap(),
            ),
        ],
        Some(nan_meta),
    )
    .unwrap();
    assert!(matches!(
        Exlr8Checkpoint::from_bytes(bad_shape_bytes),
        Err(Exlr8Error::InvalidShape { .. })
    ));

    // 9) Shape mismatch in Exlr8Linear::new MUST fail closed.
    assert!(matches!(
        Exlr8Linear::from_dense_f32(
            Exlr8Version::V2,
            &weights,
            8,
            32,
            12, // not multiple of 16
            None,
            None,
            Dtype::Float32,
        ),
        Err(Exlr8Error::Runtime(_))
    ));
}
