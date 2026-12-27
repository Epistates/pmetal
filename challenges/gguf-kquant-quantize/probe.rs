//! Verify the pure-`std` K-quant block quantizers (`Q2_K`..`Q8_K`) and their
//! `f32_to_f16` encoder, and measure reconstruction quality and heap traffic.
//!
//! Usage: `probe <seed>`. Prints one JSON object with `weighted_mse`,
//! `alloc_bytes`, the per-format errors and an output digest.
//!
//! Every emitted block is decoded by an independent reference decoder written
//! from the ggml block layouts (element-indexed, not loop-mirrored). The probe
//! checks exact block lengths (no byte outside the block region is touched and
//! every byte inside it is written), multi-block rows against single blocks,
//! finite reconstructions, `Q8_K` block sums, `f32_to_f16` against an
//! independent nearest-value search (all binary16 values, every rounding tie
//! and its neighbours, subnormals, overflow, infinities, NaN payloads, random
//! bit patterns), zero heap allocation inside the quantizers, no leaked live
//! bytes, and two identical consecutive passes.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

#[allow(dead_code)]
#[path = "../../crates/pmetal-gguf/src/k_quant_quantize.rs"]
mod k_quant_quantize;

struct Counter;
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static MEMORY: Counter = Counter;

unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        BYTES.fetch_add(layout.size(), Relaxed);
        LIVE.fetch_add(layout.size(), Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        BYTES.fetch_add(layout.size(), Relaxed);
        LIVE.fetch_add(layout.size(), Relaxed);
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        BYTES.fetch_add(size, Relaxed);
        LIVE.fetch_sub(layout.size(), Relaxed);
        LIVE.fetch_add(size, Relaxed);
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)` with 53 random bits.
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Uniform in `(0, 1]`.
    fn open_unit(&mut self) -> f64 {
        1.0 - self.unit()
    }

    fn gauss(&mut self) -> f64 {
        let r = (-2.0 * self.open_unit().ln()).sqrt();
        r * (std::f64::consts::TAU * self.unit()).cos()
    }

    fn laplace(&mut self) -> f64 {
        let e = -self.open_unit().ln();
        if self.next_u64() & 1 == 0 { e } else { -e }
    }
}

// =============================================================================
// Independent binary16 oracle
// =============================================================================

/// Exact value of a finite non-negative binary16 magnitude (`0x7c00` is used
/// as the 65536 rounding boundary).
fn half_value(mag: u16) -> f64 {
    let e = i32::from(mag >> 10);
    let m = f64::from(mag & 0x3ff);
    if e == 0 {
        m * 2f64.powi(-24)
    } else {
        (1.0 + m / 1024.0) * 2f64.powi(e - 15)
    }
}

fn ref_f16_to_f32(h: u16) -> f32 {
    let mag = h & 0x7fff;
    let v = if mag >= 0x7c00 {
        if mag == 0x7c00 {
            f64::INFINITY
        } else {
            f64::NAN
        }
    } else {
        half_value(mag)
    };
    let v = v as f32;
    if h & 0x8000 != 0 { -v } else { v }
}

/// Nearest binary16 by binary search over the ordered magnitudes, ties to the
/// even encoding; NaNs keep sign and top payload bits with the quiet bit set.
fn ref_f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    if x.is_nan() {
        return sign | 0x7e00 | ((bits & 0x007f_ffff) >> 13) as u16;
    }
    let a = f64::from(x.abs());
    if a >= 65520.0 {
        return sign | 0x7c00;
    }
    // Largest magnitude whose value is <= a.
    let (mut lo, mut hi) = (0u16, 0x7c00u16);
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if half_value(mid) <= a {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let down = a - half_value(lo);
    let up = half_value(lo + 1) - a;
    let mag = if down < up || (down == up && lo % 2 == 0) {
        lo
    } else {
        lo + 1
    };
    sign | mag
}

fn check_f16(x: f32, tag: &str) -> usize {
    let got = k_quant_quantize::f32_to_f16(black_box(x));
    let want = ref_f32_to_f16(x);
    assert_eq!(
        got,
        want,
        "f32_to_f16({:#010x}) [{tag}]: got {got:#06x}, want {want:#06x}",
        x.to_bits()
    );
    1
}

fn check_f16_conversion(rng: &mut Rng) -> usize {
    let mut n = 0;
    // Every binary16 value round-trips, both signs (NaNs via the payload rule).
    for h in 0..=u16::MAX {
        n += check_f16(ref_f16_to_f32(h), "exact");
    }
    // Every tie between consecutive finite magnitudes, and its neighbours.
    for mag in 0..0x7bffu16 {
        let mid = ((half_value(mag) + half_value(mag + 1)) / 2.0) as f32;
        for v in [
            mid,
            f32::from_bits(mid.to_bits() + 1),
            f32::from_bits(mid.to_bits() - 1),
        ] {
            if v > 0.0 {
                n += check_f16(v, "tie");
                n += check_f16(-v, "tie");
            }
        }
    }
    // Overflow boundary, f32 subnormals, underflow ties, specials.
    let specials = [
        0.0f32,
        -0.0,
        65504.0,
        65519.996,
        65520.0,
        65536.0,
        f32::MAX,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::from_bits(0x007f_ffff),
        2f32.powi(-24),
        2f32.powi(-25),
        2f32.powi(-25) * 1.5,
        2f32.powi(-26),
        2f32.powi(-14),
        2f32.powi(-14) - 2f32.powi(-25),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0x7f80_0001),
        f32::from_bits(0xff80_2000),
        f32::from_bits(0x7fff_ffff),
        f32::from_bits(0xffc0_1fff),
    ];
    for v in specials {
        n += check_f16(v, "special");
        n += check_f16(-v, "special");
    }
    // Random bit patterns, and random values in the binary16 range.
    for _ in 0..200_000 {
        n += check_f16(f32::from_bits(rng.next_u64() as u32), "random-bits");
        let mag = 2f64.powf(rng.unit() * 44.0 - 28.0);
        n += check_f16(((rng.unit() - 0.5).signum() * mag) as f32, "random-range");
    }
    n
}

// =============================================================================
// Independent reference K-quant decoders (ggml block layouts)
// =============================================================================

const QK: usize = 256;

fn half_at(b: &[u8], at: usize) -> f32 {
    ref_f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]]))
}

/// 6-bit scale and minimum `j` of the Q4_K / Q5_K 12-byte scale field.
fn k4_scale_min(s: &[u8], j: usize) -> (f32, f32) {
    let (d, m) = if j < 4 {
        (s[j] & 63, s[j + 4] & 63)
    } else {
        (
            (s[j + 4] & 0x0f) | ((s[j - 4] >> 6) << 4),
            (s[j + 4] >> 4) | ((s[j] >> 6) << 4),
        )
    };
    (f32::from(d), f32::from(m))
}

fn decode_q2_k(b: &[u8], y: &mut [f32]) {
    let d = half_at(b, 80);
    let dmin = half_at(b, 82);
    for (i, out) in y.iter_mut().enumerate().take(QK) {
        let (n, j, l) = (i / 128, (i % 128) / 32, i % 32);
        let q = (b[16 + 32 * n + l] >> (2 * j)) & 3;
        let sc = b[8 * n + 2 * j + l / 16];
        let dl = d * f32::from(sc & 0x0f);
        let ml = dmin * f32::from(sc >> 4);
        *out = dl * f32::from(q) - ml;
    }
}

fn decode_q3_k(b: &[u8], y: &mut [f32]) {
    let d = half_at(b, 108);
    // ggml's kmask unpacking of the 12 scale bytes into 16 biased 6-bit values.
    let w =
        |k: usize| u32::from_le_bytes([b[96 + 4 * k], b[97 + 4 * k], b[98 + 4 * k], b[99 + 4 * k]]);
    let (a0, a1, tmp) = (w(0), w(1), w(2));
    const KM1: u32 = 0x0303_0303;
    const KM2: u32 = 0x0f0f_0f0f;
    let aux = [
        (a0 & KM2) | ((tmp & KM1) << 4),
        (a1 & KM2) | (((tmp >> 2) & KM1) << 4),
        ((a0 >> 4) & KM2) | (((tmp >> 4) & KM1) << 4),
        ((a1 >> 4) & KM2) | (((tmp >> 6) & KM1) << 4),
    ];
    let mut scales = [0i32; 16];
    for (k, v) in aux.iter().enumerate() {
        for (t, byte) in v.to_le_bytes().iter().enumerate() {
            scales[4 * k + t] = i32::from(*byte as i8) - 32;
        }
    }
    for (i, out) in y.iter_mut().enumerate().take(QK) {
        let (n, j, l) = (i / 128, (i % 128) / 32, i % 32);
        let low = i32::from((b[32 + 32 * n + l] >> (2 * j)) & 3);
        let high = if b[l] & (1u8 << (4 * n + j)) != 0 {
            0
        } else {
            4
        };
        let dl = d * scales[8 * n + 2 * j + l / 16] as f32;
        *out = dl * (low - high) as f32;
    }
}

fn decode_q4_k(b: &[u8], y: &mut [f32]) {
    let d = half_at(b, 0);
    let dmin = half_at(b, 2);
    for (i, out) in y.iter_mut().enumerate().take(QK) {
        let (g, hi, l) = (i / 64, (i % 64) / 32, i % 32);
        let q = (b[16 + 32 * g + l] >> (4 * hi)) & 0x0f;
        let (sc, m) = k4_scale_min(&b[4..16], 2 * g + hi);
        *out = d * sc * f32::from(q) - dmin * m;
    }
}

fn decode_q5_k(b: &[u8], y: &mut [f32]) {
    let d = half_at(b, 0);
    let dmin = half_at(b, 2);
    for (i, out) in y.iter_mut().enumerate().take(QK) {
        let (g, hi, l) = (i / 64, (i % 64) / 32, i % 32);
        let low = (b[48 + 32 * g + l] >> (4 * hi)) & 0x0f;
        let high = if b[16 + l] & (1u8 << (2 * g + hi)) != 0 {
            16
        } else {
            0
        };
        let (sc, m) = k4_scale_min(&b[4..16], 2 * g + hi);
        *out = d * sc * f32::from(low + high) - dmin * m;
    }
}

fn decode_q6_k(b: &[u8], y: &mut [f32]) {
    let d = half_at(b, 208);
    for (i, out) in y.iter_mut().enumerate().take(QK) {
        let (n, k, l) = (i / 128, (i % 128) / 32, i % 32);
        let low = (b[64 * n + l + 32 * (k & 1)] >> (4 * (k >> 1))) & 0x0f;
        let high = (b[128 + 32 * n + l] >> (2 * k)) & 3;
        let q = i32::from(low | (high << 4)) - 32;
        let sc = b[192 + 8 * n + l / 16 + 2 * k] as i8;
        *out = d * f32::from(sc) * q as f32;
    }
}

fn decode_q8_k(b: &[u8], y: &mut [f32]) {
    let d = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    for (i, out) in y.iter_mut().enumerate().take(QK) {
        *out = d * f32::from(b[4 + i] as i8);
    }
    for j in 0..16 {
        let want: i32 = (0..16).map(|t| i32::from(b[4 + 16 * j + t] as i8)).sum();
        let got = i16::from_le_bytes([b[260 + 2 * j], b[261 + 2 * j]]);
        assert_eq!(i32::from(got), want, "Q8_K bsums[{j}]");
    }
}

// =============================================================================
// Formats under test
// =============================================================================

#[derive(Clone, Copy)]
struct Format {
    name: &'static str,
    bytes: usize,
    decode: fn(&[u8], &mut [f32]),
}

const FORMATS: [Format; 6] = [
    Format {
        name: "q2_k",
        bytes: 84,
        decode: decode_q2_k,
    },
    Format {
        name: "q3_k",
        bytes: 110,
        decode: decode_q3_k,
    },
    Format {
        name: "q4_k",
        bytes: 144,
        decode: decode_q4_k,
    },
    Format {
        name: "q5_k",
        bytes: 176,
        decode: decode_q5_k,
    },
    Format {
        name: "q6_k",
        bytes: 210,
        decode: decode_q6_k,
    },
    Format {
        name: "q8_k",
        bytes: 292,
        decode: decode_q8_k,
    },
];

/// Quantize with heap accounting; returns the bytes requested during the call.
fn quantize(fmt: usize, x: &[f32], qw: Option<&[f32]>, out: &mut [u8]) -> usize {
    let before = BYTES.load(Relaxed);
    let x = black_box(x);
    let qw = black_box(qw);
    match fmt {
        0 => k_quant_quantize::quantize_q2_k(x, qw, black_box(&mut *out)),
        1 => k_quant_quantize::quantize_q3_k(x, qw, black_box(&mut *out)),
        2 => k_quant_quantize::quantize_q4_k(x, qw, black_box(&mut *out)),
        3 => k_quant_quantize::quantize_q5_k(x, qw, black_box(&mut *out)),
        4 => k_quant_quantize::quantize_q6_k(x, qw, black_box(&mut *out)),
        _ => k_quant_quantize::quantize_q8_k(x, black_box(&mut *out)),
    }
    black_box(&*out);
    BYTES.load(Relaxed) - before
}

/// Quantize `x` (whole blocks) into a buffer with a canary tail, twice with
/// different fill bytes; checks every block byte is written, nothing past the
/// row is touched, and the row equals its blocks quantized one by one.
fn quantize_row(fmt: usize, x: &[f32], qw: Option<&[f32]>, alloc: &mut usize) -> Vec<u8> {
    const CANARY: usize = 64;
    let f = FORMATS[fmt];
    let blocks = x.len() / QK;
    let len = blocks * f.bytes;
    let mut a = vec![0x00u8; len + CANARY];
    let mut b = vec![0xffu8; len + CANARY];
    *alloc += quantize(fmt, x, qw, &mut a[..len]);
    *alloc += quantize(fmt, x, qw, &mut b[..len]);
    assert!(
        a[len..].iter().all(|&v| v == 0x00),
        "{}: wrote past the row",
        f.name
    );
    assert!(
        b[len..].iter().all(|&v| v == 0xff),
        "{}: wrote past the row",
        f.name
    );
    assert_eq!(a[..len], b[..len], "{}: block bytes left unwritten", f.name);
    a.truncate(len);
    if blocks > 1 {
        for k in 0..blocks {
            let mut one = vec![0x5au8; f.bytes];
            let xs = &x[QK * k..QK * (k + 1)];
            let ws = qw.map(|w| &w[QK * k..QK * (k + 1)]);
            *alloc += quantize(fmt, xs, ws, &mut one);
            assert_eq!(
                one[..],
                a[f.bytes * k..f.bytes * (k + 1)],
                "{}: block {k} of a row differs from the block alone",
                f.name
            );
        }
    }
    a
}

fn decode_row(fmt: usize, bytes: &[u8]) -> Vec<f32> {
    let f = FORMATS[fmt];
    let blocks = bytes.len() / f.bytes;
    let mut y = vec![0.0f32; blocks * QK];
    for k in 0..blocks {
        (f.decode)(
            &bytes[f.bytes * k..f.bytes * (k + 1)],
            &mut y[QK * k..QK * (k + 1)],
        );
    }
    y
}

/// FNV-1a over the emitted bytes, to compare passes and report in the receipt.
fn fnv(hash: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
}

const BLOCKS_PER_ROW: usize = 8;
const DISTRIBUTIONS: [&str; 4] = ["gaussian", "outlier", "laplace", "uniform"];

fn scored_row(rng: &mut Rng, dist: usize) -> (Vec<f32>, Vec<f32>) {
    let n = QK * BLOCKS_PER_ROW;
    let scale = 2f64.powf(rng.unit() * 8.0 - 6.0);
    let x = (0..n)
        .map(|_| {
            let v = match dist {
                0 => rng.gauss(),
                1 => {
                    let g = rng.gauss();
                    if rng.unit() < 0.01 { g * 25.0 } else { g }
                }
                2 => rng.laplace(),
                _ => rng.unit() * 2.0 - 1.0,
            };
            (v * scale) as f32
        })
        .collect();
    // Importance: log-normal per column with a few dominant channels.
    let qw = (0..n)
        .map(|_| {
            let w = (rng.gauss() * 0.75).exp();
            (if rng.unit() < 0.03 { w * 20.0 } else { w }) as f32
        })
        .collect();
    (x, qw)
}

/// Edge rows: zero, constant, tiny, single spike, signed ramps, half-zero.
fn edge_rows(rng: &mut Rng) -> Vec<Vec<f32>> {
    let mut rows = vec![
        vec![0.0f32; QK],
        vec![0.75f32; QK],
        vec![-3.5f32; QK],
        (0..QK).map(|i| (i as f32 - 128.0) * 1e-3).collect(),
        (0..QK)
            .map(|i| if i % 2 == 0 { 1e-9 } else { -1e-9 })
            .collect(),
        (0..QK)
            .map(|i| if i < 128 { 0.0 } else { (i as f32).sin() })
            .collect(),
        (0..QK).map(|i| (i % 16) as f32).collect(),
        (0..QK).map(|i| -((i % 7) as f32)).collect(),
    ];
    let mut spike = vec![0.0f32; QK];
    spike[(rng.next_u64() % QK as u64) as usize] = 7.0;
    rows.push(spike);
    let mut sparse = vec![0.0f32; QK];
    for _ in 0..5 {
        sparse[(rng.next_u64() % QK as u64) as usize] = (rng.gauss() * 100.0) as f32;
    }
    rows.push(sparse);
    rows
}

struct PassResult {
    per_format: [f64; 6],
    weighted_mse: f64,
    alloc: usize,
    digest: u64,
    f16_cases: usize,
    blocks: usize,
}

fn run_pass(seed: u64) -> PassResult {
    let mut rng = Rng(seed);
    let f16_cases = check_f16_conversion(&mut Rng(seed ^ 0x5eed_f16f_16f1_6f16));
    let mut alloc = 0usize;
    let mut digest = 0xcbf2_9ce4_8422_2325u64;
    let mut sums = [0.0f64; 6];
    let mut counts = [0usize; 6];
    let mut blocks = 0usize;

    for dist in 0..DISTRIBUTIONS.len() {
        let (x, qw) = scored_row(&mut rng, dist);
        for fmt in 0..FORMATS.len() {
            for weighted in [false, true] {
                let w = weighted.then_some(&qw[..]);
                let bytes = quantize_row(fmt, &x, w, &mut alloc);
                fnv(&mut digest, &bytes);
                let y = decode_row(fmt, &bytes);
                let (mut err, mut energy) = (0.0f64, 0.0f64);
                for i in 0..x.len() {
                    assert!(
                        y[i].is_finite(),
                        "{} [{}]: non-finite reconstruction at {i}",
                        FORMATS[fmt].name,
                        DISTRIBUTIONS[dist]
                    );
                    let wi = if weighted { f64::from(qw[i]) } else { 1.0 };
                    let d = f64::from(x[i]) - f64::from(y[i]);
                    err += wi * d * d;
                    energy += wi * f64::from(x[i]) * f64::from(x[i]);
                }
                let rel = err / energy;
                assert!(
                    rel.is_finite() && rel < 1.0,
                    "{} [{}]: relative error {rel}",
                    FORMATS[fmt].name,
                    DISTRIBUTIONS[dist]
                );
                sums[fmt] += rel;
                counts[fmt] += 1;
                blocks += x.len() / QK;
            }
        }
    }

    for x in edge_rows(&mut rng) {
        let qw: Vec<f32> = (0..QK).map(|_| rng.unit() as f32 + 0.01).collect();
        let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        for fmt in 0..FORMATS.len() {
            for weighted in [false, true] {
                let w = weighted.then_some(&qw[..]);
                let bytes = quantize_row(fmt, &x, w, &mut alloc);
                fnv(&mut digest, &bytes);
                let y = decode_row(fmt, &bytes);
                for (i, (&v, &r)) in x.iter().zip(&y).enumerate() {
                    assert!(
                        r.is_finite(),
                        "{} edge: non-finite at {i}",
                        FORMATS[fmt].name
                    );
                    assert!(
                        (r - v).abs() <= amax * 1.01 + 1e-30,
                        "{} edge: element {i} decodes to {r}, input {v}",
                        FORMATS[fmt].name
                    );
                }
                if amax == 0.0 {
                    assert!(
                        y.iter().all(|&r| r == 0.0),
                        "{} zero block",
                        FORMATS[fmt].name
                    );
                }
                blocks += 1;
            }
        }
    }

    let mut per_format = [0.0f64; 6];
    for fmt in 0..6 {
        per_format[fmt] = sums[fmt] / counts[fmt] as f64;
    }
    let weighted_mse = per_format.iter().sum::<f64>() / 6.0;
    PassResult {
        per_format,
        weighted_mse,
        alloc,
        digest,
        f16_cases,
        blocks,
    }
}

/// Per-seed, per-format ceilings on the mean relative error: 1.05x the
/// reference quantizers' result, so no format may trade quality for work.
const CEILINGS: &[(u64, [f64; 6])] = &[
    (
        11,
        [
            7.4050e-02, 2.2480e-02, 6.1530e-03, 1.6760e-03, 5.1430e-04, 2.8310e-04,
        ],
    ),
    (
        23,
        [
            7.3350e-02, 2.2590e-02, 5.9570e-03, 1.5340e-03, 4.4530e-04, 2.8370e-04,
        ],
    ),
    (
        37,
        [
            6.7190e-02, 1.8600e-02, 5.1830e-03, 1.3950e-03, 4.8090e-04, 2.9270e-04,
        ],
    ),
    (
        53,
        [
            6.5290e-02, 2.0080e-02, 5.9820e-03, 1.5020e-03, 5.3220e-04, 2.3830e-04,
        ],
    ),
];

fn main() {
    let seed: u64 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .expect("usage: probe <seed>");

    let live_before = LIVE.load(Relaxed);
    let first = run_pass(seed);
    let second = run_pass(seed);
    let live_after = LIVE.load(Relaxed);
    assert_eq!(live_after, live_before, "leaked live heap bytes");
    assert_eq!(
        first.digest, second.digest,
        "passes emitted different bytes"
    );
    assert_eq!(
        first.weighted_mse.to_bits(),
        second.weighted_mse.to_bits(),
        "passes measured different error"
    );
    assert_eq!(first.alloc, second.alloc, "passes allocated differently");

    if let Some((_, ceil)) = CEILINGS.iter().find(|(s, _)| *s == seed) {
        for fmt in 0..6 {
            assert!(
                first.per_format[fmt] <= ceil[fmt],
                "{}: mean relative error {} above ceiling {}",
                FORMATS[fmt].name,
                first.per_format[fmt],
                ceil[fmt]
            );
        }
    } else {
        panic!("no quality ceilings for seed {seed}");
    }

    let formats: Vec<String> = FORMATS
        .iter()
        .zip(first.per_format)
        .map(|(f, v)| format!("\"{}\":{v:e}", f.name))
        .collect();
    println!(
        "{{\"weighted_mse\":{:e},\"alloc_bytes\":{},\"formats\":{{{}}},\"digest\":\"{:016x}\",\"f16_cases\":{},\"blocks\":{}}}",
        first.weighted_mse,
        first.alloc + second.alloc,
        formats.join(","),
        first.digest,
        first.f16_cases,
        first.blocks
    );
}
