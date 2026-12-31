use super::*;

#[test]
fn weight_norm_reconstructs_across_all_trailing_axes() {
    // g shape [2, 1, 1], v shape [2, 2, 2]
    // Row 0: [3, 4, 0, 0] -> norm = 5 -> scaled by 2 => [1.2, 1.6, 0, 0]
    // Row 1: [0, 0, 0, 2] -> norm = 2 -> scaled by 6 => [0, 0, 0, 6]
    let g = Array::from_f32_slice(&[2.0, 6.0], &[2, 1, 1]);
    let v = Array::from_f32_slice(&[3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0], &[2, 2, 2]);
    let w = reconstruct_weight_norm_trailing(&g, &v);
    w.eval();
    let got = w.as_slice::<f32>();
    assert!((got[0] - 1.2).abs() < 1e-5, "{got:?}");
    assert!((got[1] - 1.6).abs() < 1e-5, "{got:?}");
    assert!((got[7] - 6.0).abs() < 1e-5, "{got:?}");
}

#[test]
fn small_stft16_roundtrips_signal() {
    let stft = SmallStft16::new().expect("stft16");
    let n = 640usize;
    let wav: Vec<f32> = (0..n)
        .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 24_000.0).sin() * 0.4)
        .collect();
    let s = Array::from_f32_slice(&wav, &[1, n as i32]);
    let spec = stft.stft(&s);
    spec.eval();
    let re = ops::slice_axis(&spec, 1, 0, N_FREQS);
    let im = ops::slice_axis(&spec, 1, N_FREQS, N_FFT + 2);
    let mag = re.square().add(&im.square()).sqrt();
    // Verify shape and energy preservation (atan2 via CPU for test simplicity).
    re.eval();
    im.eval();
    let phase_vals: Vec<f32> = re
        .as_slice::<f32>()
        .iter()
        .zip(im.as_slice::<f32>())
        .map(|(&r, &i)| i.atan2(r))
        .collect();
    let phase = Array::from_f32_slice(&phase_vals, re.shape());
    let rec = stft.istft(&mag, &phase).expect("istft16");
    rec.eval();
    let got = rec.as_slice::<f32>();
    assert_eq!(got.len(), n);
    let max_err = got[16..n - 16]
        .iter()
        .zip(&wav[16..n - 16])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err < 1e-3, "max_err={max_err}");
}
