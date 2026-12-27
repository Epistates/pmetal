//! Verify GGUF MXFP4/UE4M3/E8M0 codec bit-exactness and zero heap allocation
//! against an independent reference oracle across two deterministic passes.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal-gguf/src/fp4.rs"]
mod fp4;

struct Counter;
static BYTES: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static MEMORY: Counter = Counter;

unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        BYTES.fetch_add(layout.size(), Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        BYTES.fetch_add(size, Relaxed);
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }
}

const REF_KVALUES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

fn ref_e8m0_to_fp32_half(x: u8) -> f32 {
    if x == 0 {
        f32::from_bits(0x0020_0000)
    } else if x == 1 {
        f32::from_bits(0x0040_0000)
    } else {
        f32::from_bits((u32::from(x) - 1) << 23)
    }
}

fn ref_ue4m3_to_fp32(x: u8) -> f32 {
    let v = x & 0x7f;
    if v == 0 || v == 0x7f {
        return 0.0;
    }
    let exp = ((v >> 3) & 0x0f) as i32;
    let man = (v & 0x07) as i32;
    let raw = if exp == 0 {
        (man as f32) * 2.0f32.powi(-9)
    } else {
        (1.0 + (man as f32) / 8.0) * 2.0f32.powi(exp - 7)
    };
    raw * 0.5
}

fn ref_fp32_to_ue4m3(mut x: f32) -> u8 {
    if x <= 0.0 || !x.is_finite() {
        return 0;
    }
    if x > 448.0 {
        x = 448.0;
    }
    let bits = x.to_bits();
    let fp32_exp = ((bits >> 23) & 0xff) as i32 - 127;
    let fp32_man = ((bits >> 20) & 0x07) as i32;
    let mut e = fp32_exp + 7;
    if e <= 0 {
        let m = (x * 512.0 + 0.5) as i32;
        if m > 7 {
            return 8;
        }
        if m < 1 {
            return 0;
        }
        return m as u8;
    }
    if e > 15 {
        return 0x7e;
    }
    let r = ((bits >> 19) & 1) as i32;
    let mut m = fp32_man + r;
    if m > 7 {
        m = 0;
        e += 1;
    }
    if e > 15 || (e == 15 && m >= 7) {
        return 0x7e;
    }
    ((e << 3) | m) as u8
}

fn ref_best_index_mxfp4(value: f32, scale: f32) -> u8 {
    let mut best_i = 0usize;
    let mut best_err = (REF_KVALUES[0] as f32 * scale - value).abs();
    for (i, &q) in REF_KVALUES.iter().enumerate().skip(1) {
        let err = (q as f32 * scale - value).abs();
        if err < best_err {
            best_i = i;
            best_err = err;
        }
    }
    best_i as u8
}

#[inline(never)]
fn run_pass(seed: u64) {
    let mut rng = SplitMix64(seed);
    let before = BYTES.load(Relaxed);

    assert_eq!(black_box(fp4::KVALUES_MXFP4), REF_KVALUES);

    // Exhaustive 8-bit scale conversion checks (bit-exact IEEE-754).
    for x in 0..=255u8 {
        let got_e8 = fp4::e8m0_to_fp32_half(black_box(x));
        let exp_e8 = ref_e8m0_to_fp32_half(x);
        assert_eq!(
            got_e8.to_bits(),
            exp_e8.to_bits(),
            "e8m0_to_fp32_half mismatch at {x:#04x}"
        );

        let got_u4 = fp4::ue4m3_to_fp32(black_box(x));
        let exp_u4 = ref_ue4m3_to_fp32(x);
        assert_eq!(
            got_u4.to_bits(),
            exp_u4.to_bits(),
            "ue4m3_to_fp32 mismatch at {x:#04x}"
        );
    }

    // Special / boundary values including full E4M3FN exp=15 octave and NaN/Inf.
    let specials: &[f32] = &[
        0.0,
        -0.0,
        -1.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1e-9,
        1.0 / 1024.0,
        1.0 / 512.0,
        7.5 / 512.0,
        8.0 / 512.0,
        0.015625,
        1.0,
        1.5,
        240.0,
        256.0,
        288.0,
        320.0,
        352.0,
        384.0,
        416.0,
        448.0,
        448.1,
        1000.0,
        f32::MAX,
    ];
    for &x in specials {
        assert_eq!(
            fp4::fp32_to_ue4m3(black_box(x)),
            ref_fp32_to_ue4m3(x),
            "fp32_to_ue4m3 mismatch at {x:?}"
        );
    }
    // Confirm explicit exp=15 finite codes never clamp below 448 and never emit 0x7f.
    for &(val, code) in &[
        (256.0f32, 0x78u8),
        (288.0, 0x79),
        (320.0, 0x7a),
        (352.0, 0x7b),
        (384.0, 0x7c),
        (416.0, 0x7d),
        (448.0, 0x7e),
        (1000.0, 0x7e),
    ] {
        assert_eq!(fp4::fp32_to_ue4m3(black_box(val)), code);
    }

    // Randomized fp32 -> ue4m3 across magnitudes, subnormals, and bit patterns.
    for _ in 0..8_192 {
        let bits = rng.next_u32();
        let x = f32::from_bits(bits);
        assert_eq!(
            fp4::fp32_to_ue4m3(black_box(x)),
            ref_fp32_to_ue4m3(x),
            "fp32_to_ue4m3 mismatch at bits={bits:#010x} ({x:?})"
        );
        // Also test positive values scaled around [0, 512].
        let scaled = ((bits & 0x00ff_ffff) as f32) / (1u32 << 15) as f32;
        assert_eq!(
            fp4::fp32_to_ue4m3(black_box(scaled)),
            ref_fp32_to_ue4m3(scaled),
            "fp32_to_ue4m3 mismatch at scaled={scaled:?}"
        );
    }

    // Edge cases for best_index_mxfp4 (ties, zero/negative scales, exact hits).
    for &(v, s) in &[
        (0.0f32, 1.0f32),
        (0.5, 1.0),
        (-0.5, 1.0),
        (5.0, 1.0),
        (7.0, 1.0),
        (10.0, 1.0),
        (-10.0, 1.0),
        (12.0, 0.0),
        (3.5, -0.5),
        (f32::NAN, 1.0),
        (1.0, f32::NAN),
        (100.0, 2.0),
    ] {
        assert_eq!(
            fp4::best_index_mxfp4(black_box(v), black_box(s)),
            ref_best_index_mxfp4(v, s),
            "best_index_mxfp4 mismatch at v={v}, s={s}"
        );
    }

    for _ in 0..8_192 {
        let v_raw = (rng.next_u32() as i32) as f32 / (1u32 << 27) as f32;
        let s_raw = ((rng.next_u32() & 0xffff) as f32 - 32768.0) / 1024.0;
        assert_eq!(
            fp4::best_index_mxfp4(black_box(v_raw), black_box(s_raw)),
            ref_best_index_mxfp4(v_raw, s_raw),
            "best_index_mxfp4 mismatch at v={v_raw}, s={s_raw}"
        );
    }

    let delta = BYTES.load(Relaxed) - before;
    assert_eq!(delta, 0, "codec must perform zero heap allocations, got {delta}");
}

fn main() {
    run_pass(0x6a09_e667_f3bc_c908);
    run_pass(0xbb67_ae85_84ca_a73b);
}
