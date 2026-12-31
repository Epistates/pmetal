use super::*;

fn lcg(seed: &mut u32) -> f32 {
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    ((*seed >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
}

fn rmsnorm(x: &[f32], gamma: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter().zip(gamma).map(|(v, g)| v * inv * g).collect()
}

fn matvec(w: &[f32], in_features: usize, x: &[f32]) -> Vec<f32> {
    w.chunks(in_features)
        .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

fn max_rel_err(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs() / x.abs().max(1e-3))
        .fold(0.0, f32::max)
}

#[test]
fn awq_search_never_worse_than_plain_rtn() {
    let (n_in, n_out) = (64, 16);
    let mut seed = 0xdead_beef_u32;
    let weights: Vec<f32> = (0..n_out * n_in).map(|_| lcg(&mut seed)).collect();
    let absmax = vec![1.0_f32; n_in];
    let cw = activation_weights(&absmax);
    let plan = AwqConfig::default().search(&weights, n_in, &absmax, 4, 64, false);
    let id = vec![1.0_f32; n_in];
    let plain = rtn_reconstruction_mse(
        &weights,
        &weights,
        n_in,
        n_out,
        &id,
        &cw,
        4,
        64,
        false,
        AwqScaleDtype::Bf16,
    );
    assert!(plan.mse <= plain * 1.0001);
}

#[test]
fn awq_helps_salient_channel_at_q2() {
    let n_in = 32;
    let mut weights = vec![10.0_f32; n_in];
    weights[31] = 0.001;
    let mut absmax = vec![0.01_f32; n_in];
    absmax[31] = 100.0;
    let plan = AwqConfig::default().search(&weights, n_in, &absmax, 2, 32, false);
    let cw = activation_weights(&absmax);
    let id = vec![1.0_f32; n_in];
    let plain = rtn_reconstruction_mse(
        &weights,
        &weights,
        n_in,
        1,
        &id,
        &cw,
        2,
        32,
        false,
        AwqScaleDtype::Bf16,
    );
    assert!(plan.mse < plain, "awq={} vs plain={plain}", plan.mse);
}

#[test]
fn streaming_bf16_and_f16_match_f32_and_row_subsample() {
    let (n_in, n_out) = (64, 32);
    let mut seed = 17_u32;
    let raw_vals: Vec<f32> = (0..n_out * n_in).map(|_| lcg(&mut seed)).collect();
    let bf16_vals: Vec<f32> = raw_vals
        .iter()
        .map(|&v| bf16_to_f32(f32_to_bf16(v)))
        .collect();
    let bf16_bytes: Vec<u8> = bf16_vals
        .iter()
        .flat_map(|&v| f32_to_bf16(v).to_le_bytes())
        .collect();
    let f16_vals: Vec<f32> = raw_vals
        .iter()
        .map(|&v| f16_to_f32(f32_to_f16(v)))
        .collect();
    let f16_bytes: Vec<u8> = f16_vals
        .iter()
        .flat_map(|&v| f32_to_f16(v).to_le_bytes())
        .collect();
    let absmax: Vec<f32> = (0..n_in)
        .map(|j| if j % 8 == 0 { 20.0 } else { 0.5 })
        .collect();
    let cw = activation_weights(&absmax);
    let cfg = AwqConfig::default();

    let (p_f32, c_f32) = cfg.search_group_weighted_curve(
        &[GroupMember {
            weights: MemberData::F32(&bf16_vals),
            in_features: n_in,
            bits: 3,
            group_size: 32,
            symmetric: false,
            scale_dtype: AwqScaleDtype::Bf16,
        }],
        &absmax,
        &cw,
    );
    let (p_bf16, c_bf16) = cfg.search_group_weighted_curve(
        &[GroupMember {
            weights: MemberData::Bf16(&bf16_bytes),
            in_features: n_in,
            bits: 3,
            group_size: 32,
            symmetric: false,
            scale_dtype: AwqScaleDtype::Bf16,
        }],
        &absmax,
        &cw,
    );
    assert_eq!(p_f32.alpha, p_bf16.alpha);
    assert_eq!(c_f32, c_bf16);

    let (p_f16_ref, c_f16_ref) = cfg.search_group_weighted_curve(
        &[GroupMember {
            weights: MemberData::F32(&f16_vals),
            in_features: n_in,
            bits: 4,
            group_size: 32,
            symmetric: false,
            scale_dtype: AwqScaleDtype::F16,
        }],
        &absmax,
        &cw,
    );
    let (p_f16, c_f16) = cfg.search_group_weighted_curve(
        &[GroupMember {
            weights: MemberData::F16(&f16_bytes),
            in_features: n_in,
            bits: 4,
            group_size: 32,
            symmetric: false,
            scale_dtype: AwqScaleDtype::F16,
        }],
        &absmax,
        &cw,
    );
    assert_eq!(p_f16_ref.alpha, p_f16.alpha);
    assert_eq!(c_f16_ref, c_f16);
}

#[test]
fn fold_group_norm_and_biased_down_up_are_fp_exact() {
    let (hidden, inter) = (32, 64);
    let mut seed = 42_u32;
    let gamma: Vec<f32> = (0..hidden).map(|_| 1.0 + 0.3 * lcg(&mut seed)).collect();
    let gate: Vec<f32> = (0..inter * hidden).map(|_| lcg(&mut seed)).collect();
    let up: Vec<f32> = (0..inter * hidden).map(|_| lcg(&mut seed)).collect();
    let b_up: Vec<f32> = (0..inter).map(|_| 0.4 * lcg(&mut seed)).collect();
    let down: Vec<f32> = (0..hidden * inter).map(|_| lcg(&mut seed)).collect();
    let x: Vec<f32> = (0..hidden).map(|_| lcg(&mut seed) * 2.0).collect();

    // 1) Norm -> {gate, up}
    let abs_in: Vec<f32> = (0..hidden)
        .map(|j| if j % 4 == 0 { 12.0 } else { 0.8 })
        .collect();
    let norm_plan = AwqConfig::default().search_group(
        &[
            GroupMember {
                weights: MemberData::F32(&gate),
                in_features: hidden,
                bits: 4,
                group_size: 32,
                symmetric: false,
                scale_dtype: AwqScaleDtype::Bf16,
            },
            GroupMember {
                weights: MemberData::F32(&up),
                in_features: hidden,
                bits: 4,
                group_size: 32,
                symmetric: false,
                scale_dtype: AwqScaleDtype::Bf16,
            },
        ],
        &abs_in,
    );
    let y_ref = rmsnorm(&x, &gamma, 1e-6);
    let g_ref = matvec(&gate, hidden, &y_ref);
    let u_ref = matvec(&up, hidden, &y_ref);

    let (mut g2, mut u2, mut gamma2) = (gate.clone(), up.clone(), gamma.clone());
    let norm_group = FoldGroup {
        name: "norm".into(),
        consumer_paths: vec!["gate".into(), "up".into()],
        upstream_path: "norm.weight".into(),
        upstream_bias_path: None,
        kind: FoldKind::Gamma,
        upstream_rows: UpstreamRows::All,
        tile: FoldTile::Identity,
    };
    fold_group_apply_f32(
        &norm_group,
        &norm_plan,
        &mut [&mut g2, &mut u2],
        &mut gamma2,
        None,
        hidden,
        1,
    );
    let y2 = rmsnorm(&x, &gamma2, 1e-6);
    assert!(max_rel_err(&g_ref, &matvec(&g2, hidden, &y2)) < 1e-4);
    assert!(max_rel_err(&u_ref, &matvec(&u2, hidden, &y2)) < 1e-4);

    // 2) Biased up -> down
    let abs_mid: Vec<f32> = (0..inter)
        .map(|j| if j % 8 == 0 { 16.0 } else { 0.5 })
        .collect();
    let down_plan = AwqConfig::default().search(&down, inter, &abs_mid, 4, 64, false);
    let silu = |v: f32| v / (1.0 + (-v).exp());
    let run_mlp = |uw: &[f32], ub: &[f32], dw: &[f32]| -> Vec<f32> {
        let h: Vec<f32> = matvec(&gate, hidden, &x)
            .iter()
            .zip(matvec(uw, hidden, &x))
            .zip(ub)
            .map(|((g, u), b)| silu(*g) * (u + b))
            .collect();
        matvec(dw, inter, &h)
    };
    let out_ref = run_mlp(&up, &b_up, &down);
    let (mut up_f, mut b_f, mut down_f) = (up.clone(), b_up.clone(), down.clone());
    let down_group = FoldGroup {
        name: "down".into(),
        consumer_paths: vec!["down".into()],
        upstream_path: "up.weight".into(),
        upstream_bias_path: Some("up.bias".into()),
        kind: FoldKind::Rows,
        upstream_rows: UpstreamRows::All,
        tile: FoldTile::Identity,
    };
    fold_group_apply_f32(
        &down_group,
        &down_plan,
        &mut [&mut down_f],
        &mut up_f,
        Some(&mut b_f),
        inter,
        hidden,
    );
    let out_folded = run_mlp(&up_f, &b_f, &down_f);
    assert!(max_rel_err(&out_ref, &out_folded) < 1e-4);
}

#[test]
fn member_data_slice_and_imatrix_profile_conversion() {
    let data: Vec<f32> = (0..2 * 4 * 8).map(|i| i as f32).collect();
    let md = MemberData::F32(&data);
    let expert1 = md.slice(32, 32);
    let mut row = vec![0.0_f32; 8];
    expert1.row_into(1, 8, &mut row);
    assert_eq!(row, vec![40.0, 41.0, 42.0, 43.0, 44.0, 45.0, 46.0, 47.0]);

    let mut im = pmetal_gguf::imatrix::IMatrix::new();
    im.data
        .insert("blk.0.attn_q.weight".to_string(), vec![1.0, 4.0, 9.0, 16.0]);
    im.ncalls.insert("blk.0.attn_q.weight".to_string(), 1);
    let prof = AwqProfile::from_imatrix(&im, 128);
    let (abs, ms) = prof
        .stats_for("model.layers.0.self_attn.q_proj.weight")
        .unwrap();
    assert_eq!(abs, &[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(ms.unwrap(), &[1.0, 4.0, 9.0, 16.0]);
}
