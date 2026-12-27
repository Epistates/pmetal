//! Count requested heap bytes of the Pillow / torchvision RGB8 resampler kernel
//! and prove it is bit-exact (0/255 difference) against an independent,
//! literal transliteration of Pillow's `ImagingResample` (22-bit taps) and of
//! torch's `int16` antialiased uint8 kernel.
use std::alloc::{GlobalAlloc, Layout, System};
use std::f64::consts::PI;
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[allow(dead_code)]
#[path = "../../crates/pmetal-data/src/pillow_kernel.rs"]
mod pillow_kernel;
use pillow_kernel::{ResampleFilter, resize_rgb8_slice, resize_rgb8_torchvision_slice};

struct Counter;
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicIsize = AtomicIsize::new(0);

#[global_allocator]
static MEMORY: Counter = Counter;

unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        BYTES.fetch_add(layout.size(), Relaxed);
        LIVE.fetch_add(layout.size() as isize, Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        BYTES.fetch_add(layout.size(), Relaxed);
        LIVE.fetch_add(layout.size() as isize, Relaxed);
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        BYTES.fetch_add(size, Relaxed);
        LIVE.fetch_add(size as isize - layout.size() as isize, Relaxed);
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as isize, Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

// ---------------------------------------------------------------------------
// Deterministic PRNG (SplitMix64).
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

// ---------------------------------------------------------------------------
// Independent oracle: Pillow's `Resample.c` and torch's
// `_compute_index_ranges_int16_weights`, written pixel-wise on `[u8; 3]`
// triples with `i32` accumulators, exactly as the C sources do.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum Flavor {
    Pillow,
    Torch,
}

/// Filter weight, the way Pillow's `Resample.c` defines each filter.
fn o_filter(code: u8, x: f64) -> f64 {
    match code {
        // Lanczos, written the way the pmetal docs define it: truncated sinc
        // product on the argument scaled by pi once.
        1 => {
            let a = x.abs();
            if a == 0.0 {
                1.0
            } else if a >= 3.0 {
                0.0
            } else {
                let t = a * PI;
                (t.sin() / t) * ((t / 3.0).sin() / (t / 3.0))
            }
        }
        2 => {
            let a = x.abs();
            if a < 1.0 { 1.0 - a } else { 0.0 }
        }
        _ => {
            let a = -0.5;
            let x = x.abs();
            if x < 1.0 {
                ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
            } else if x < 2.0 {
                (((x - 5.0) * x + 8.0) * x - 4.0) * a
            } else {
                0.0
            }
        }
    }
}

fn o_support(code: u8) -> f64 {
    match code {
        1 => 3.0,
        2 => 1.0,
        _ => 2.0,
    }
}

struct OAxis {
    xmin: Vec<usize>,
    xcnt: Vec<usize>,
    k: Vec<Vec<i32>>,
    bits: u32,
}

fn o_axis(in_size: usize, out_size: usize, code: u8, flavor: Flavor) -> OAxis {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = if scale < 1.0 { 1.0 } else { scale };
    let support = o_support(code) * filterscale;
    let ss = 1.0 / filterscale;
    let mut xmin = Vec::new();
    let mut xcnt = Vec::new();
    let mut pre: Vec<Vec<f64>> = Vec::new();
    let mut max_w = 0.0f64;
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let mut lo = (center - support + 0.5) as i64;
        if lo < 0 {
            lo = 0;
        }
        let mut hi = (center + support + 0.5) as i64;
        if hi > in_size as i64 {
            hi = in_size as i64;
        }
        let n = (hi - lo).max(0) as usize;
        let mut k = vec![0.0f64; n];
        let mut ww = 0.0;
        for (x, slot) in k.iter_mut().enumerate() {
            let w = o_filter(code, ((x as i64 + lo) as f64 - center + 0.5) * ss);
            *slot = w;
            ww += w;
        }
        for slot in k.iter_mut() {
            if ww != 0.0 {
                *slot /= ww;
            }
            if *slot > max_w {
                max_w = *slot;
            }
        }
        xmin.push(lo as usize);
        xcnt.push(n);
        pre.push(k);
    }
    let bits = match flavor {
        Flavor::Pillow => 22,
        Flavor::Torch => {
            // Largest precision p <= 22 whose doubled-tap rounding still fits
            // below 2^15, searched downwards (torch searches upwards).
            let mut p: u32 = 22;
            while p > 0 && ((0.5 + max_w * f64::from(1u32 << p)) as i64) >= (1 << 15) {
                p -= 1;
            }
            p
        }
    };
    let one = f64::from(1u32 << bits);
    let k = pre
        .iter()
        .map(|row| {
            row.iter()
                .map(|&w| {
                    if w < 0.0 {
                        (-0.5 + w * one) as i32
                    } else {
                        (0.5 + w * one) as i32
                    }
                })
                .collect()
        })
        .collect();
    OAxis {
        xmin,
        xcnt,
        k,
        bits,
    }
}

fn o_clip(ss: i32, bits: u32) -> u8 {
    (ss >> bits).clamp(0, 255) as u8
}

fn o_resize(
    src: &[u8],
    sw: usize,
    sh: usize,
    ow: usize,
    oh: usize,
    code: u8,
    flavor: Flavor,
) -> Vec<u8> {
    if sw == 0 || sh == 0 || ow == 0 || oh == 0 {
        return vec![0; ow * oh * 3];
    }
    let mut img: Vec<[u8; 3]> = src.chunks(3).map(|p| [p[0], p[1], p[2]]).collect();
    let (mut w, mut h) = (sw, sh);
    if ow != w {
        let ax = o_axis(w, ow, code, flavor);
        let mut next = vec![[0u8; 3]; ow * h];
        for y in 0..h {
            for x in 0..ow {
                let mut acc = [1i32 << (ax.bits - 1); 3];
                for (j, &kv) in ax.k[x].iter().enumerate().take(ax.xcnt[x]) {
                    let px = img[y * w + ax.xmin[x] + j];
                    for c in 0..3 {
                        acc[c] += i32::from(px[c]) * kv;
                    }
                }
                for c in 0..3 {
                    next[y * ow + x][c] = o_clip(acc[c], ax.bits);
                }
            }
        }
        img = next;
        w = ow;
    }
    if oh != h {
        let ax = o_axis(h, oh, code, flavor);
        let mut next = vec![[0u8; 3]; w * oh];
        for y in 0..oh {
            for x in 0..w {
                let mut acc = [1i32 << (ax.bits - 1); 3];
                for (j, &kv) in ax.k[y].iter().enumerate().take(ax.xcnt[y]) {
                    let px = img[(ax.xmin[y] + j) * w + x];
                    for c in 0..3 {
                        acc[c] += i32::from(px[c]) * kv;
                    }
                }
                for c in 0..3 {
                    next[y * w + x][c] = o_clip(acc[c], ax.bits);
                }
            }
        }
        img = next;
        h = oh;
    }
    assert_eq!((w, h), (ow, oh));
    img.into_iter().flatten().collect()
}

// ---------------------------------------------------------------------------
// Inputs.
// ---------------------------------------------------------------------------

fn make_image(w: usize, h: usize, regime: u64, rng: &mut Rng) -> Vec<u8> {
    let mut out = vec![0u8; w * h * 3];
    let cell = 2 + rng.below(8) as usize;
    let flat = [
        rng.below(256) as u8,
        rng.below(256) as u8,
        rng.below(256) as u8,
    ];
    for y in 0..h {
        for x in 0..w {
            let px = match regime % 4 {
                // Uniform noise.
                0 => [
                    rng.below(256) as u8,
                    rng.below(256) as u8,
                    rng.below(256) as u8,
                ],
                // Hard 0/255 checkerboard edges: maximal bicubic overshoot.
                1 => {
                    let v = if ((x / cell) + (y / cell)) % 2 == 0 {
                        0
                    } else {
                        255
                    };
                    [v, 255 - v, v]
                }
                // Smooth ramps.
                2 => [
                    (x * 255 / w.max(1)) as u8,
                    (y * 255 / h.max(1)) as u8,
                    ((x + y) * 255 / (w + h).max(1)) as u8,
                ],
                // Flat field.
                _ => flat,
            };
            out[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&px);
        }
    }
    out
}

/// `(src_w, src_h, out_w, out_h)` regimes: coprime, >20x down, up, single axis,
/// identity, degenerate.
const FIXED_CASES: &[(usize, usize, usize, usize)] = &[
    (97, 61, 53, 89),
    (61, 97, 89, 53),
    (13, 7, 11, 5),
    (211, 149, 67, 101),
    (1000, 30, 40, 29),
    (30, 900, 29, 40),
    (640, 480, 31, 23),
    (1200, 9, 7, 9),
    (9, 1100, 9, 6),
    (5, 3, 64, 47),
    (17, 13, 201, 157),
    (1, 1, 9, 9),
    (2, 2, 33, 17),
    (64, 48, 64, 13),
    (64, 48, 19, 48),
    (16, 16, 16, 16),
    (1, 50, 7, 50),
    (7, 5, 0, 3),
    (0, 5, 3, 3),
];

fn fnv(hash: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
}

/// One full pass. Returns (requested bytes inside the kernel, output hash).
fn pass() -> (usize, u64) {
    let mut rng = Rng(0x51_77_0F_11_0A_C3_EE_01);
    let mut cases: Vec<(usize, usize, usize, usize)> = FIXED_CASES.to_vec();
    for _ in 0..60 {
        cases.push((
            1 + rng.below(96) as usize,
            1 + rng.below(96) as usize,
            1 + rng.below(96) as usize,
            1 + rng.below(96) as usize,
        ));
    }
    let filters = [
        (ResampleFilter::Lanczos, 1u8),
        (ResampleFilter::Bilinear, 2),
        (ResampleFilter::Bicubic, 3),
    ];
    let live_before = LIVE.load(Relaxed);
    let mut kernel_bytes = 0usize;
    let mut hash = 0xCBF2_9CE4_8422_2325u64;
    let mut checked = 0usize;
    for &(sw, sh, ow, oh) in &cases {
        for regime in 0..4u64 {
            let src = make_image(sw, sh, regime, &mut rng);
            // Only small images, one regime, are metered: the large cases
            // exist to catch wrong taps, and would otherwise drown the metric.
            let metered = regime == 0 && sw * sh <= 1024 && ow * oh <= 1024;
            for &(filter, code) in &filters {
                for flavor in [Flavor::Pillow, Flavor::Torch] {
                    let before = BYTES.load(Relaxed);
                    let got = match flavor {
                        Flavor::Pillow => resize_rgb8_slice(
                            black_box(&src),
                            black_box(sw),
                            black_box(sh),
                            black_box(ow),
                            black_box(oh),
                            black_box(filter),
                        ),
                        Flavor::Torch => resize_rgb8_torchvision_slice(
                            black_box(&src),
                            black_box(sw),
                            black_box(sh),
                            black_box(ow),
                            black_box(oh),
                            black_box(filter),
                        ),
                    };
                    if metered {
                        kernel_bytes += BYTES.load(Relaxed) - before;
                    }
                    let got = black_box(got);
                    let want = o_resize(&src, sw, sh, ow, oh, code, flavor);
                    assert_eq!(got.len(), want.len(), "length {sw}x{sh}->{ow}x{oh}");
                    let mut max_diff = 0u8;
                    let mut wrong = 0usize;
                    for (a, b) in got.iter().zip(&want) {
                        let d = a.abs_diff(*b);
                        if d != 0 {
                            wrong += 1;
                            max_diff = max_diff.max(d);
                        }
                    }
                    assert!(
                        wrong == 0,
                        "{} {sw}x{sh}->{ow}x{oh} filter {code} regime {regime}: {wrong} bytes \
                         differ, max {max_diff}/255",
                        if flavor == Flavor::Pillow {
                            "pillow"
                        } else {
                            "torch"
                        },
                    );
                    fnv(&mut hash, &got);
                    checked += 1;
                    if regime == 3 && !got.is_empty() && !src.is_empty() {
                        // Taps sum to one up to fixed-point rounding, so a flat
                        // field moves by at most one level.
                        let flat = [src[0], src[1], src[2]];
                        assert!(
                            got.chunks(3)
                                .all(|p| (0..3).all(|c| p[c].abs_diff(flat[c]) <= 1)),
                            "flat field drifted {sw}x{sh}->{ow}x{oh}"
                        );
                    }
                }
            }
        }
    }
    assert_eq!(checked, cases.len() * 24);
    assert_eq!(
        LIVE.load(Relaxed),
        live_before,
        "kernel leaked live heap bytes across a pass"
    );
    (kernel_bytes, hash)
}

fn main() {
    let (first_bytes, first_hash) = pass();
    let (second_bytes, second_hash) = pass();
    assert_eq!(first_hash, second_hash, "passes disagree");
    assert_eq!(first_bytes, second_bytes, "allocation not repeatable");
    eprintln!("fingerprint {first_hash:016x}");
    println!("{}", black_box(first_bytes + second_bytes));
}
