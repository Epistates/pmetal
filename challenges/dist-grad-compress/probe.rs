//! Allocation counts for the exact gradient compression codec used in production.
use std::alloc::{GlobalAlloc, Layout, System};
use std::borrow::Cow;
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal-distributed/src/compress_codec.rs"]
mod compress_codec;
use compress_codec::{
    F16_MAX_F32, SplitMix64, add_bf16_to, add_fp16_to, add_full_to, add_int8_to, add_onebit_to,
    add_sparse_to, bf16_to_f32, clamp_fraction, compress_bf16, compress_fp16, compress_int8,
    compress_onebit, compress_random, compress_topk, f16_to_f32, f32_to_bf16, f32_to_f16,
    fold_error_feedback, update_error_feedback,
};

struct Counter;
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicIsize = AtomicIsize::new(0);
static COUNTING: AtomicBool = AtomicBool::new(false);

#[global_allocator]
static MEMORY: Counter = Counter;

unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.load(Relaxed) {
            BYTES.fetch_add(layout.size(), Relaxed);
        }
        LIVE.fetch_add(layout.size() as isize, Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if COUNTING.load(Relaxed) {
            BYTES.fetch_add(size, Relaxed);
        }
        LIVE.fetch_add(size as isize - layout.size() as isize, Relaxed);
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as isize, Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn gen_noise(seed: u64, len: usize) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0
        })
        .collect()
}

// Independent IEEE-754 reference conversions matching half 2.7.1.
fn ref_f32_to_f16(value: f32) -> u16 {
    let x = value.to_bits();
    let sign = x & 0x8000_0000u32;
    let exp = x & 0x7F80_0000u32;
    let man = x & 0x007F_FFFFu32;
    if exp == 0x7F80_0000u32 {
        let nan_bit = if man == 0 { 0 } else { 0x0200u32 };
        return ((sign >> 16) | 0x7C00u32 | nan_bit | (man >> 13)) as u16;
    }
    let half_sign = sign >> 16;
    let unbiased_exp = ((exp >> 23) as i32) - 127;
    let half_exp = unbiased_exp + 15;
    if half_exp >= 0x1F {
        return (half_sign | 0x7C00u32) as u16;
    }
    if half_exp <= 0 {
        if 14 - half_exp > 24 {
            return half_sign as u16;
        }
        let man = man | 0x0080_0000u32;
        let mut half_man = man >> (14 - half_exp);
        let round_bit = 1u32 << (13 - half_exp);
        if (man & round_bit) != 0 && (man & (3 * round_bit - 1)) != 0 {
            half_man += 1;
        }
        return (half_sign | half_man) as u16;
    }
    let half_exp = (half_exp as u32) << 10;
    let half_man = man >> 13;
    let round_bit = 0x0000_1000u32;
    if (man & round_bit) != 0 && (man & (3 * round_bit - 1)) != 0 {
        ((half_sign | half_exp | half_man) + 1) as u16
    } else {
        (half_sign | half_exp | half_man) as u16
    }
}

fn ref_f16_to_f32(bits: u16) -> f32 {
    if bits & 0x7FFFu16 == 0 {
        return f32::from_bits((bits as u32) << 16);
    }
    let half_sign = (bits & 0x8000u16) as u32;
    let half_exp = (bits & 0x7C00u16) as u32;
    let half_man = (bits & 0x03FFu16) as u32;
    if half_exp == 0x7C00u32 {
        return if half_man == 0 {
            f32::from_bits((half_sign << 16) | 0x7F80_0000u32)
        } else {
            f32::from_bits((half_sign << 16) | 0x7FC0_0000u32 | (half_man << 13))
        };
    }
    let sign = half_sign << 16;
    let unbiased_exp = ((half_exp as i32) >> 10) - 15;
    if half_exp == 0 {
        let mut m = half_man;
        let mut e = 0u32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e += 1;
        }
        m &= 0x03FF;
        let exp = (127 - 15 - (e - 1)) << 23;
        return f32::from_bits(sign | exp | (m << 13));
    }
    f32::from_bits(sign | (((unbiased_exp + 127) as u32) << 23) | (half_man << 13))
}

fn ref_f32_to_bf16(value: f32) -> u16 {
    let x = value.to_bits();
    if x & 0x7FFF_FFFFu32 > 0x7F80_0000u32 {
        return ((x >> 16) | 0x0040u32) as u16;
    }
    let round_bit = 0x0000_8000u32;
    if (x & round_bit) != 0 && (x & (3 * round_bit - 1)) != 0 {
        (x >> 16) as u16 + 1
    } else {
        (x >> 16) as u16
    }
}

fn ref_bf16_to_f32(bits: u16) -> f32 {
    if bits & 0x7FFFu16 > 0x7F80u16 {
        f32::from_bits(((bits as u32) | 0x0040u32) << 16)
    } else {
        f32::from_bits((bits as u32) << 16)
    }
}

fn ref_topk(gradients: &[f32], ratio: f32) -> (Vec<u32>, Vec<f32>) {
    let n = gradients.len();
    let k = ((n as f64 * f64::from(ratio)) as usize).max(1).min(n);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        gradients[b]
            .abs()
            .total_cmp(&gradients[a].abs())
            .then(a.cmp(&b))
    });
    let mut indices: Vec<u32> = order[..k].iter().map(|&i| i as u32).collect();
    indices.sort_unstable();
    let values = indices.iter().map(|&i| gradients[i as usize]).collect();
    (indices, values)
}

fn ref_random(
    gradients: &[f32],
    probability: f32,
    rescale: bool,
    seed: u64,
) -> (Vec<u32>, Vec<f32>) {
    let mut state = seed ^ 0x5DEE_CE66_D1CE_4E5B;
    let p = f64::from(probability);
    let factor = if rescale { (1.0 / p) as f32 } else { 1.0 };
    let mut indices = Vec::new();
    let mut values = Vec::new();
    for (i, &val) in gradients.iter().enumerate() {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let u = (z >> 11) as f64 * (1.0 / (1u64 << 53) as f64);
        if u < p || !val.is_finite() {
            indices.push(i as u32);
            values.push(val * factor);
        }
    }
    (indices, values)
}

fn assert_bits_eq(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: len mismatch");
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{label}[{i}]: got {a} ({:#010x}), expected {b} ({:#010x})",
            a.to_bits(),
            b.to_bits()
        );
    }
}

fn verify_ieee_and_edges() {
    COUNTING.store(false, Relaxed);
    let base_live = LIVE.load(Relaxed);
    {

    // Exhaustive u16 decode parity for f16 and bf16.
    for bits in 0..=u16::MAX {
        assert_eq!(
            f16_to_f32(bits).to_bits(),
            ref_f16_to_f32(bits).to_bits(),
            "f16_to_f32({bits:#06x})"
        );
        assert_eq!(
            bf16_to_f32(bits).to_bits(),
            ref_bf16_to_f32(bits).to_bits(),
            "bf16_to_f32({bits:#06x})"
        );
    }

    // Targeted rounding boundaries (ties-to-even, subnormals, overflow, signed zero, NaN).
    let special_f32s: &[f32] = &[
        0.0,
        -0.0,
        f32::from_bits(0x3300_0000), // 2^-25 exact half of min f16 subnormal -> even (0)
        f32::from_bits(0x3300_0001), // just above 2^-25 -> min f16 subnormal
        f32::from_bits(0x3380_0000), // min f16 subnormal 2^-24
        f32::from_bits(0x33C0_0000), // 1.5 * 2^-24 -> rounds to even (2 * 2^-24)
        f32::from_bits(0x387F_E000), // max f16 subnormal
        f32::from_bits(0x387F_F000), // tie -> smallest normal f16
        f32::from_bits(0x3880_0000), // smallest normal f16
        f32::from_bits(0x3C00_1000), // 1.0 + half ULP -> ties to even (1.0)
        f32::from_bits(0x3C00_3000), // 1.0 + 1.5 ULP -> ties to even (1.0 + 2 ULP)
        65_504.0,
        65_519.996,
        65_520.0,
        -65_504.0,
        -65_520.0,
        f32::from_bits(0x3F80_8000), // bf16 tie to even -> 0x3F80
        f32::from_bits(0x3F81_8000), // bf16 tie to even -> 0x3F82
        f32::from_bits(0x7F7F_FFFF), // max finite f32 -> bf16 +Inf
        f32::from_bits(0xFF7F_FFFF), // min finite f32 -> bf16 -Inf
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0x7F80_0001), // sNaN
        f32::from_bits(0xFFC0_1234), // negative qNaN with payload
    ];
    for &x in special_f32s {
        assert_eq!(
            f32_to_f16(x),
            ref_f32_to_f16(x),
            "f32_to_f16({:#010x})",
            x.to_bits()
        );
        assert_eq!(
            f32_to_bf16(x),
            ref_f32_to_bf16(x),
            "f32_to_bf16({:#010x})",
            x.to_bits()
        );
    }

    // clamp_fraction
    for bad in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let c = clamp_fraction(bad);
        assert!(c > 0.0 && c <= 1.0 && c.is_finite());
    }
    assert_eq!(clamp_fraction(7.0), 1.0);
    assert_eq!(clamp_fraction(0.25), 0.25);

    // Empty inputs across all 6 modes.
    let empty: &[f32] = &[];
    assert_eq!(compress_topk(empty, 0.5), (vec![], vec![]));
    let mut rng = SplitMix64::new(1);
    assert_eq!(compress_random(empty, 0.5, true, &mut rng), (vec![], vec![]));
    assert_eq!(compress_fp16(empty), vec![]);
    assert_eq!(compress_bf16(empty), vec![]);
    let (i8_empty, i8_scale) = compress_int8(empty);
    assert!(i8_empty.is_empty() && i8_scale == 1.0);
    let (ob_empty, ob_scale) = compress_onebit(empty);
    assert!(ob_empty.is_empty() && ob_scale == 0.0);

    // All zeros.
    let zeros = vec![0.0f32; 33];
    let (z_i8, z_scale) = compress_int8(&zeros);
    assert!(z_i8.iter().all(|&x| x == 0) && z_scale == 1.0);
    let (z_ob, z_ob_scale) = compress_onebit(&zeros);
    assert!(z_ob.iter().all(|&b| b == 0) && z_ob_scale == 0.0);

    // FP16 saturation and INT8 rounding.
    let sat = compress_fp16(&[1.0e6, -1.0e6, 3.0]);
    let mut sat_out = vec![0.0f32; 3];
    add_fp16_to(&sat, &mut sat_out);
    assert_eq!(sat_out, vec![F16_MAX_F32, -F16_MAX_F32, 3.0]);

    let (r_i8, r_scale) = compress_int8(&[127.0, 0.6, -0.6, 0.4, -0.4]);
    let mut r_out = vec![0.0f32; 5];
    add_int8_to(&r_i8, r_scale, &mut r_out);
    assert_eq!(r_out, vec![127.0, 1.0, -1.0, 0.0, 0.0]);

    // Large finite values for OneBit.
    let huge = [f32::MAX, -f32::MAX];
    let (h_signs, h_scale) = compress_onebit(&huge);
    let mut h_out = vec![0.0f32; 2];
    add_onebit_to(&h_signs, h_scale, &mut h_out);
    assert_eq!(h_out, huge);

    // Non-finite propagation for all 6 modes.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut v = vec![0.5f32; 64];
        v[41] = bad;

        let (ti, tv) = compress_topk(&v, 0.1);
        let mut tout = vec![0.0f32; 64];
        add_sparse_to(&ti, &tv, &mut tout);
        assert!(!tout[41].is_finite(), "topk bad={bad}");

        let mut rr = SplitMix64::new(9);
        let (ri, rv) = compress_random(&v, 0.1, false, &mut rr);
        let mut rout = vec![0.0f32; 64];
        add_sparse_to(&ri, &rv, &mut rout);
        assert!(!rout[41].is_finite(), "random bad={bad}");

        let fp = compress_fp16(&v);
        let mut fpout = vec![0.0f32; 64];
        add_fp16_to(&fp, &mut fpout);
        assert!(!fpout[41].is_finite(), "fp16 bad={bad}");

        let bf = compress_bf16(&v);
        let mut bfout = vec![0.0f32; 64];
        add_bf16_to(&bf, &mut bfout);
        assert!(!bfout[41].is_finite(), "bf16 bad={bad}");

        let (q, qs) = compress_int8(&v);
        assert!(qs.is_nan(), "int8 bad={bad}");
        let mut qout = vec![0.0f32; 64];
        add_int8_to(&q, qs, &mut qout);
        assert!(qout.iter().all(|x| x.is_nan()));

        let (ob, os) = compress_onebit(&v);
        assert!(os.is_nan() && ob.iter().all(|&b| b == 0), "onebit bad={bad}");
        let mut obout = vec![0.0f32; 64];
        add_onebit_to(&ob, os, &mut obout);
        assert!(obout.iter().all(|x| x.is_nan()));
    }

    // Sparse out-of-range index ignored; add_full_to works.
    let mut sp = vec![0.0f32; 2];
    add_sparse_to(&[99, 1], &[5.0, 2.5], &mut sp);
    assert_eq!(sp, vec![0.0, 2.5]);
    add_full_to(&[1.0, -0.5], &mut sp);
    assert_eq!(sp, vec![1.0, 2.0]);

    // Residual length mismatch discarded cleanly.
    let (working, mismatch) = fold_error_feedback(&[5.0, 6.0], Some(vec![1.0, 2.0, 3.0, 4.0]));
    assert_eq!(mismatch, Some((4, 2)));
    assert_eq!(working.as_ref(), &[5.0, 6.0]);
    }

    assert_eq!(LIVE.load(Relaxed), base_live, "edge checks leaked bytes");
}

#[derive(Clone, Copy)]
enum Mode {
    TopK(f32),
    Random(f32),
    FP16,
    BF16,
    INT8,
    OneBit,
}

fn run_mode_pass(mode: Mode, len: usize, steps: usize, seed: u64, with_ef: bool) -> usize {
    let base_live = LIVE.load(Relaxed);
    let inputs: Vec<Vec<f32>> = (0..steps)
        .map(|s| {
            let mut g = gen_noise(seed.wrapping_add(s as u64 * 97), len);
            // Inject exact ties for TopK stability.
            if matches!(mode, Mode::TopK(_)) {
                for x in g.iter_mut().step_by(7) {
                    *x = x.signum() * 1.25;
                }
            }
            g
        })
        .collect();

    let mut fed = vec![0.0f64; len];
    let mut sent_sum = vec![0.0f64; len];
    let mut rng_state_seed = seed ^ 0xCAFE_BABE;
    let mut oracle_ef: Option<Vec<f32>> = None;

    let start_bytes = BYTES.load(Relaxed);

    {
        let mut residual: Option<Vec<f32>> = None;
        let mut rng = SplitMix64::new(rng_state_seed);
        let mut step_out = vec![0.0f32; len];

        for g in &inputs {
            for (f, &x) in fed.iter_mut().zip(g) {
                *f += f64::from(x);
            }

            // Compute oracle working buffer (without counting).
            let oracle_work: Cow<'_, [f32]> = if with_ef {
                if let Some(mut e) = oracle_ef.take() {
                    e.iter_mut().zip(g).for_each(|(a, b)| *a += b);
                    Cow::Owned(e)
                } else {
                    Cow::Borrowed(g.as_slice())
                }
            } else {
                Cow::Borrowed(g.as_slice())
            };

            COUNTING.store(true, Relaxed);
            let working = if with_ef {
                let (w, mismatch) = fold_error_feedback(black_box(g.as_slice()), residual.take());
                assert!(mismatch.is_none());
                w
            } else {
                Cow::Borrowed(g.as_slice())
            };
            COUNTING.store(false, Relaxed);

            step_out.fill(0.0);
            let mut oracle_out = vec![0.0f32; len];

            match mode {
                Mode::TopK(ratio) => {
                    COUNTING.store(true, Relaxed);
                    let (idx, vals) = compress_topk(black_box(&working), black_box(ratio));
                    add_sparse_to(&idx, &vals, &mut step_out);
                    if with_ef {
                        let next_r = update_error_feedback(working, |dst| {
                            add_sparse_to(&idx, &vals, dst);
                        });
                        residual = Some(next_r);
                    }
                    COUNTING.store(false, Relaxed);

                    let (ri, rv) = ref_topk(&oracle_work, ratio);
                    assert_eq!(idx, ri, "topk indices mismatch");
                    assert_bits_eq(&vals, &rv, "topk values");
                    for (&i, &v) in ri.iter().zip(&rv) {
                        oracle_out[i as usize] += v;
                    }
                }
                Mode::Random(prob) => {
                    let rescale = !with_ef;
                    COUNTING.store(true, Relaxed);
                    let (idx, vals) =
                        compress_random(black_box(&working), black_box(prob), rescale, &mut rng);
                    add_sparse_to(&idx, &vals, &mut step_out);
                    if with_ef {
                        let next_r = update_error_feedback(working, |dst| {
                            add_sparse_to(&idx, &vals, dst);
                        });
                        residual = Some(next_r);
                    }
                    COUNTING.store(false, Relaxed);

                    // Advance reference RNG to stay synchronized per step.
                    let (ri, rv) = ref_random(&oracle_work, prob, rescale, rng_state_seed);
                    // Sync seed by advancing state the exact same number of draws.
                    let mut st = rng_state_seed ^ 0x5DEE_CE66_D1CE_4E5B;
                    for _ in 0..oracle_work.len() {
                        st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
                    }
                    rng_state_seed = st ^ 0x5DEE_CE66_D1CE_4E5B;
                    assert_eq!(idx, ri, "random indices mismatch");
                    assert_bits_eq(&vals, &rv, "random values");
                    for (&i, &v) in ri.iter().zip(&rv) {
                        oracle_out[i as usize] += v;
                    }
                }
                Mode::FP16 => {
                    COUNTING.store(true, Relaxed);
                    let packed = compress_fp16(black_box(&working));
                    add_fp16_to(&packed, &mut step_out);
                    if with_ef {
                        let next_r = update_error_feedback(working, |dst| {
                            add_fp16_to(&packed, dst);
                        });
                        residual = Some(next_r);
                    }
                    COUNTING.store(false, Relaxed);

                    let expected: Vec<u16> = oracle_work
                        .iter()
                        .map(|&x| {
                            ref_f32_to_f16(if x.is_finite() {
                                x.clamp(-F16_MAX_F32, F16_MAX_F32)
                            } else {
                                x
                            })
                        })
                        .collect();
                    assert_eq!(packed, expected, "fp16 bits mismatch");
                    for (o, &b) in oracle_out.iter_mut().zip(&expected) {
                        *o += ref_f16_to_f32(b);
                    }
                }
                Mode::BF16 => {
                    COUNTING.store(true, Relaxed);
                    let packed = compress_bf16(black_box(&working));
                    add_bf16_to(&packed, &mut step_out);
                    if with_ef {
                        let next_r = update_error_feedback(working, |dst| {
                            add_bf16_to(&packed, dst);
                        });
                        residual = Some(next_r);
                    }
                    COUNTING.store(false, Relaxed);

                    let expected: Vec<u16> =
                        oracle_work.iter().map(|&x| ref_f32_to_bf16(x)).collect();
                    assert_eq!(packed, expected, "bf16 bits mismatch");
                    for (o, &b) in oracle_out.iter_mut().zip(&expected) {
                        *o += ref_bf16_to_f32(b);
                    }
                }
                Mode::INT8 => {
                    COUNTING.store(true, Relaxed);
                    let (data, scale) = compress_int8(black_box(&working));
                    add_int8_to(&data, scale, &mut step_out);
                    if with_ef {
                        let next_r = update_error_feedback(working, |dst| {
                            add_int8_to(&data, scale, dst);
                        });
                        residual = Some(next_r);
                    }
                    COUNTING.store(false, Relaxed);

                    let max_abs = oracle_work.iter().fold(0.0f32, |a, x| a.max(x.abs()));
                    let poisoned = oracle_work.iter().any(|x| !x.is_finite());
                    let exp_scale = if poisoned {
                        f32::NAN
                    } else if max_abs == 0.0 {
                        1.0
                    } else {
                        max_abs / 127.0
                    };
                    let exp_data: Vec<i8> = oracle_work
                        .iter()
                        .map(|&x| (x / exp_scale).round().clamp(-127.0, 127.0) as i8)
                        .collect();
                    assert_eq!(scale.to_bits(), exp_scale.to_bits(), "int8 scale mismatch");
                    assert_eq!(data, exp_data, "int8 data mismatch");
                    for (o, &q) in oracle_out.iter_mut().zip(&exp_data) {
                        *o += f32::from(q) * exp_scale;
                    }
                }
                Mode::OneBit => {
                    COUNTING.store(true, Relaxed);
                    let (signs, scale) = compress_onebit(black_box(&working));
                    add_onebit_to(&signs, scale, &mut step_out);
                    if with_ef {
                        let next_r = update_error_feedback(working, |dst| {
                            add_onebit_to(&signs, scale, dst);
                        });
                        residual = Some(next_r);
                    }
                    COUNTING.store(false, Relaxed);

                    let poisoned = oracle_work.iter().any(|x| !x.is_finite());
                    let mut exp_signs = vec![0u8; oracle_work.len().div_ceil(8)];
                    let exp_scale = if poisoned {
                        f32::NAN
                    } else {
                        for (i, &val) in oracle_work.iter().enumerate() {
                            if val > 0.0 {
                                exp_signs[i / 8] |= 1 << (i % 8);
                            }
                        }
                        (oracle_work.iter().map(|x| f64::from(x.abs())).sum::<f64>()
                            / oracle_work.len().max(1) as f64) as f32
                    };
                    assert_eq!(scale.to_bits(), exp_scale.to_bits(), "onebit scale mismatch");
                    assert_eq!(signs, exp_signs, "onebit signs mismatch");
                    for (i, o) in oracle_out.iter_mut().enumerate() {
                        let pos = (exp_signs[i / 8] >> (i % 8)) & 1 == 1;
                        *o += if pos { exp_scale } else { -exp_scale };
                    }
                }
            }

            assert_bits_eq(&step_out, &oracle_out, "decompressed output");
            for (s, &x) in sent_sum.iter_mut().zip(&step_out) {
                *s += f64::from(x);
            }
            if with_ef {
                let mut next_oracle = oracle_work.into_owned();
                next_oracle
                    .iter_mut()
                    .zip(&oracle_out)
                    .for_each(|(r, s)| *r -= s);
                oracle_ef = Some(next_oracle);
            }
        }

        if with_ef {
            let res = residual.as_deref().expect("residual present");
            for i in 0..len {
                let owed = f64::from(res[i]);
                assert!(
                    (fed[i] - sent_sum[i] - owed).abs() < 1e-3,
                    "error feedback conservation failed at {i}: fed={} sent={} owed={}",
                    fed[i],
                    sent_sum[i],
                    owed
                );
            }
        }
        black_box(&step_out);
        drop(residual);
        drop(step_out);
    }

    let score = BYTES.load(Relaxed) - start_bytes;
    drop(oracle_ef);
    drop(sent_sum);
    drop(fed);
    drop(inputs);
    assert_eq!(LIVE.load(Relaxed), base_live, "leaked live bytes");
    score
}

fn main() {
    verify_ieee_and_edges();

    let modes = [
        Mode::TopK(0.1),
        Mode::Random(0.25),
        Mode::FP16,
        Mode::BF16,
        Mode::INT8,
        Mode::OneBit,
    ];

    let mut score = 0usize;
    // Two independent deterministic passes.
    for (pass, (len, steps, seed)) in [(513usize, 10usize, 11u64), (1025, 8, 29)]
        .into_iter()
        .enumerate()
    {
        for (mi, &mode) in modes.iter().enumerate() {
            let mseed = seed.wrapping_add((pass * 100 + mi * 17) as u64);
            score += run_mode_pass(mode, len, steps, mseed, true);
            if !matches!(mode, Mode::Random(_)) {
                score += run_mode_pass(mode, len, steps, mseed ^ 0x4242, false);
            }
        }
    }

    println!("{{\"score\":{score}}}");
}
