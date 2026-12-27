//! Verify `tiling_math` (tile geometry, replicate padding, single-threaded f32 bicubic
//! resampling and boundary-aware Hanning windows) against independent reference
//! oracles, while measuring heap allocations and checking for leaks.
use std::alloc::{GlobalAlloc, Layout, System};
use std::borrow::Cow;
use std::hint::black_box;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

#[allow(dead_code)]
#[path = "../../crates/pmetal-image/src/tiling_math.rs"]
mod tiling_math;
use tiling_math::{
    bicubic_resize_channels_f32_seq, boundary_aware_window, pad_to_min_tile_rgb, tile_positions,
};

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

    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        lo + (hi - lo) * u
    }

    /// Uniform in the inclusive range `lo..=hi`.
    fn next_usize(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next_u64() % ((hi - lo) as u64 + 1)) as usize
    }

    fn next_bool(&mut self) -> bool {
        self.next_u64() & 1 == 1
    }
}

fn mix(hash: &mut u64, value: u64) {
    *hash = (*hash ^ value).wrapping_mul(0x0000_0100_0000_01b3);
}

fn mix_f32(hash: &mut u64, values: &[f32]) {
    mix(hash, values.len() as u64);
    for v in values {
        mix(hash, u64::from(v.to_bits()));
    }
}

fn panics<F: FnOnce()>(f: F) -> bool {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let panicked = catch_unwind(AssertUnwindSafe(f)).is_err();
    std::panic::set_hook(prev);
    panicked
}

// ---------------------------------------------------------------------------
// Independent reference oracles
// ---------------------------------------------------------------------------

/// Starts are the multiples of `stride` strictly below `length - tile`, followed by a
/// final tile flush with the far edge.
fn ref_tile_positions(length: usize, tile: usize, stride: usize) -> Vec<usize> {
    if length <= tile {
        return vec![0];
    }
    let span = length - tile;
    let regular = span.div_ceil(stride);
    let mut out: Vec<usize> = (0..regular).map(|k| k * stride).collect();
    out.push(span);
    out
}

fn ref_padded(rgb: &[f32], h: usize, w: usize, min_tile: usize) -> (Vec<f32>, usize, usize) {
    let (ph, pw) = (h.max(min_tile), w.max(min_tile));
    let mut out = Vec::with_capacity(ph * pw * 3);
    for r in 0..ph {
        for c in 0..pw {
            let (sr, sc) = (if r < h { r } else { h - 1 }, if c < w { c } else { w - 1 });
            for ch in 0..3 {
                out.push(rgb[(sr * w + sc) * 3 + ch]);
            }
        }
    }
    (out, ph, pw)
}

/// Keys cubic convolution kernel with `a = -0.75` (PyTorch bicubic), in its textbook form.
fn ref_cubic(x: f64) -> f64 {
    let a = -0.75f64;
    let x = x.abs();
    if x <= 1.0 {
        (a + 2.0) * x.powi(3) - (a + 3.0) * x.powi(2) + 1.0
    } else if x < 2.0 {
        a * x.powi(3) - 5.0 * a * x.powi(2) + 8.0 * a * x - 4.0 * a
    } else {
        0.0
    }
}

fn ref_taps(src_len: usize, dst_len: usize) -> Vec<[(usize, f64); 4]> {
    let scale = src_len as f64 / dst_len as f64;
    (0..dst_len)
        .map(|d| {
            let real = (d as f64 + 0.5) * scale - 0.5;
            let base = real.floor() as i64;
            let mut taps = [(0usize, 0.0f64); 4];
            for (k, tap) in taps.iter_mut().enumerate() {
                let pos = base + k as i64 - 1;
                let clamped = pos.clamp(0, src_len as i64 - 1) as usize;
                *tap = (clamped, ref_cubic(real - pos as f64));
            }
            taps
        })
        .collect()
}

/// Two-pass f64 bicubic with an unclamped intermediate and a final `[0, 1]` clamp.
fn ref_resize(src: &[f32], sh: usize, sw: usize, dh: usize, dw: usize, c: usize) -> Vec<f64> {
    if sh == dh && sw == dw {
        return src.iter().map(|v| f64::from(v.clamp(0.0, 1.0))).collect();
    }
    let (xt, yt) = (ref_taps(sw, dw), ref_taps(sh, dh));
    let mut horiz = vec![0.0f64; sh * dw * c];
    for r in 0..sh {
        for x in 0..dw {
            for ch in 0..c {
                let mut acc = 0.0f64;
                for &(i, w) in &xt[x] {
                    acc += f64::from(src[(r * sw + i) * c + ch]) * w;
                }
                horiz[(r * dw + x) * c + ch] = acc;
            }
        }
    }
    let mut out = vec![0.0f64; dh * dw * c];
    for y in 0..dh {
        for x in 0..dw {
            for ch in 0..c {
                let mut acc = 0.0f64;
                for &(i, w) in &yt[y] {
                    acc += horiz[(i * dw + x) * c + ch] * w;
                }
                out[(y * dw + x) * c + ch] = acc.clamp(0.0, 1.0);
            }
        }
    }
    out
}

fn ref_hann_axis(n: usize, head: bool, tail: bool) -> Vec<f64> {
    (0..n)
        .map(|i| {
            if (head && i < n / 2) || (tail && i >= n / 2) {
                1.0
            } else {
                0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos()
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Checks
// ---------------------------------------------------------------------------

const TOL: f64 = 1e-6;

fn check_tiles(rng: &mut Rng, hash: &mut u64) {
    let mut cases: Vec<(usize, usize, usize)> = vec![
        (0, 1, 1),
        (1, 1, 1),
        (5, 5, 1),
        (6, 5, 1),
        (6, 5, 100),
        (100, 128, 64),
        (256, 128, 96),
        (256, 128, 128),
        (257, 128, 128),
        (1000, 1, 1),
        (1000, 999, 1),
        (1000, 500, 1000),
        (3, 2, usize::MAX / 2),
    ];
    for _ in 0..300 {
        let regime = rng.next_usize(0, 2);
        let (length, tile, stride) = match regime {
            0 => (
                rng.next_usize(0, 40),
                rng.next_usize(1, 12),
                rng.next_usize(1, 15),
            ),
            1 => (
                rng.next_usize(0, 600),
                rng.next_usize(1, 130),
                rng.next_usize(1, 200),
            ),
            _ => (
                rng.next_usize(500, 4000),
                rng.next_usize(64, 512),
                rng.next_usize(1, 512),
            ),
        };
        cases.push((length, tile, stride));
    }
    for (length, tile, stride) in cases {
        let got = black_box(tile_positions(
            black_box(length),
            black_box(tile),
            black_box(stride),
        ));
        let want = ref_tile_positions(length, tile, stride);
        assert_eq!(got, want, "tile_positions({length}, {tile}, {stride})");
        if length > tile {
            assert_eq!(got[0], 0);
            assert_eq!(*got.last().unwrap(), length - tile);
            assert!(got.windows(2).all(|p| p[0] < p[1] && p[1] - p[0] <= stride));
        }
        mix(hash, got.len() as u64);
        for p in &got {
            mix(hash, *p as u64);
        }
    }
    assert!(panics(|| drop(black_box(tile_positions(10, 0, 1)))));
    assert!(panics(|| drop(black_box(tile_positions(10, 4, 0)))));
}

fn check_padding(rng: &mut Rng, hash: &mut u64) {
    let mut shapes: Vec<(usize, usize, usize)> = vec![
        (1, 1, 0),
        (1, 1, 1),
        (1, 1, 5),
        (1, 2, 3),
        (4, 4, 4),
        (3, 9, 5),
        (9, 3, 5),
        (6, 6, 5),
    ];
    for _ in 0..150 {
        shapes.push((
            rng.next_usize(1, 12),
            rng.next_usize(1, 12),
            rng.next_usize(0, 16),
        ));
    }
    for (h, w, min_tile) in shapes {
        let raw_bits = rng.next_bool();
        let rgb: Vec<f32> = (0..h * w * 3)
            .map(|_| {
                if raw_bits {
                    f32::from_bits(rng.next_u64() as u32)
                } else {
                    rng.next_f32(-1000.0, 1000.0)
                }
            })
            .collect();
        let (got, gh, gw) = black_box(pad_to_min_tile_rgb(
            black_box(&rgb),
            black_box(h),
            black_box(w),
            black_box(min_tile),
        ));
        let (want, wh, ww) = ref_padded(&rgb, h, w, min_tile);
        assert_eq!((gh, gw), (wh, ww), "padded dims {h}x{w} min {min_tile}");
        assert_eq!(got.len(), want.len());
        assert!(
            got.iter()
                .zip(&want)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "padded pixels {h}x{w} min {min_tile}"
        );
        match got {
            Cow::Borrowed(slice) => {
                assert!(h >= min_tile && w >= min_tile, "borrowed despite padding");
                assert!(std::ptr::eq(slice, rgb.as_slice()), "borrowed a copy");
            }
            Cow::Owned(_) => assert!(h < min_tile || w < min_tile, "copied without padding"),
        }
        mix(hash, (gh * 1000 + gw) as u64);
        mix_f32(hash, &want);
    }
    let rgb = [0.5f32; 12];
    assert!(panics(|| drop(black_box(pad_to_min_tile_rgb(
        &rgb, 2, 3, 4
    )))));
    assert!(panics(|| drop(black_box(pad_to_min_tile_rgb(
        &[],
        0,
        3,
        4
    )))));
    assert!(panics(|| drop(black_box(pad_to_min_tile_rgb(
        &[],
        3,
        0,
        4
    )))));
}

fn make_source(rng: &mut Rng, len: usize, w: usize, c: usize, pattern: usize) -> Vec<f32> {
    match pattern {
        0 => (0..len).map(|_| rng.next_f32(0.0, 1.0)).collect(),
        1 => (0..len)
            .map(|_| if rng.next_bool() { 1.0 } else { 0.0 })
            .collect(),
        2 => (0..len)
            .map(|i| {
                if ((i / c) % w + (i / c) / w) % 2 == 0 {
                    1.0
                } else {
                    0.0
                }
            })
            .collect(),
        3 => (0..len).map(|_| rng.next_f32(-0.25, 1.25)).collect(),
        _ => vec![rng.next_f32(0.0, 1.0); len],
    }
}

fn check_resize<const C: usize>(
    rng: &mut Rng,
    (sh, sw, dh, dw): (usize, usize, usize, usize),
    pattern: usize,
    max_err: &mut f64,
    hash: &mut u64,
) {
    let src = make_source(rng, sh * sw * C, sw, C, pattern);
    let got = black_box(bicubic_resize_channels_f32_seq::<C>(
        black_box(&src),
        black_box(sh),
        black_box(sw),
        black_box(dh),
        black_box(dw),
    ));
    let want = ref_resize(&src, sh, sw, dh, dw, C);
    let ctx = format!("{sh}x{sw}->{dh}x{dw} c{C} pattern{pattern}");
    assert_eq!(got.len(), want.len(), "length {ctx}");
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            g.is_finite() && (0.0..=1.0).contains(g),
            "range {ctx}[{i}]={g}"
        );
        let err = (f64::from(*g) - w).abs();
        assert!(
            err <= TOL,
            "bicubic parity {ctx}[{i}]: got={g} want={w} err={err:e}"
        );
        if sh == dh && sw == dw {
            assert_eq!(
                g.to_bits(),
                (*w as f32).to_bits(),
                "identity bits {ctx}[{i}]"
            );
        }
        *max_err = max_err.max(err);
    }
    if pattern == 4 {
        let level = f64::from(src[0]);
        assert!(
            got.iter().all(|g| (f64::from(*g) - level).abs() <= TOL),
            "constant {ctx}"
        );
    }
    mix_f32(hash, &got);
}

fn check_bicubic(rng: &mut Rng, hash: &mut u64) -> f64 {
    let mut shapes: Vec<(usize, usize, usize, usize)> = vec![
        (1, 1, 1, 1),
        (1, 1, 5, 7),
        (1, 9, 4, 3),
        (9, 1, 3, 4),
        (2, 2, 1, 1),
        (64, 64, 1, 1),
        (3, 3, 24, 24),
        (8, 8, 8, 8),
        (8, 8, 8, 16),
        (8, 8, 16, 8),
        (61, 59, 17, 13),
        (5, 7, 40, 35),
        (16, 16, 15, 17),
    ];
    for _ in 0..70 {
        shapes.push((
            rng.next_usize(1, 40),
            rng.next_usize(1, 40),
            rng.next_usize(1, 48),
            rng.next_usize(1, 48),
        ));
    }
    let mut max_err = 0.0f64;
    for shape in shapes {
        for pattern in 0..5 {
            check_resize::<1>(rng, shape, pattern, &mut max_err, hash);
            check_resize::<3>(rng, shape, pattern, &mut max_err, hash);
        }
        let pattern4 = rng.next_usize(0, 4);
        check_resize::<4>(rng, shape, pattern4, &mut max_err, hash);
    }
    let ok = vec![0.5f32; 12];
    assert!(panics(|| drop(black_box(
        bicubic_resize_channels_f32_seq::<3>(&ok, 2, 3, 0, 4)
    ))));
    assert!(panics(|| drop(black_box(
        bicubic_resize_channels_f32_seq::<3>(&ok, 2, 3, 4, 0)
    ))));
    assert!(panics(|| drop(black_box(
        bicubic_resize_channels_f32_seq::<3>(&ok, 2, 3, 4, 4)
    ))));
    assert!(panics(|| drop(black_box(
        bicubic_resize_channels_f32_seq::<1>(&[], 0, 3, 4, 4)
    ))));
    max_err
}

fn check_windows(rng: &mut Rng, hash: &mut u64) -> f64 {
    let mut cases: Vec<(usize, usize, [bool; 4])> = Vec::new();
    for bits in 0..16 {
        let flags = [bits & 1 != 0, bits & 2 != 0, bits & 4 != 0, bits & 8 != 0];
        cases.push((8, 8, flags));
        cases.push((7, 9, flags));
        cases.push((1, 6, flags));
        cases.push((5, 1, flags));
    }
    cases.push((0, 5, [true; 4]));
    cases.push((5, 0, [false; 4]));
    for _ in 0..120 {
        let bits = rng.next_usize(0, 15);
        let flags = [bits & 1 != 0, bits & 2 != 0, bits & 4 != 0, bits & 8 != 0];
        cases.push((rng.next_usize(1, 70), rng.next_usize(1, 70), flags));
    }
    let mut max_err = 0.0f64;
    for (h, w, [top, bottom, left, right]) in cases {
        let got = black_box(boundary_aware_window(
            black_box(h),
            black_box(w),
            black_box(top),
            black_box(bottom),
            black_box(left),
            black_box(right),
        ));
        let (wy, wx) = (ref_hann_axis(h, top, bottom), ref_hann_axis(w, left, right));
        assert_eq!(got.len(), h * w, "window length {h}x{w}");
        for y in 0..h {
            for x in 0..w {
                let (g, r) = (got[y * w + x], wy[y] * wx[x]);
                let err = (f64::from(g) - r).abs();
                assert!(
                    err <= TOL,
                    "window {h}x{w} flags {top}{bottom}{left}{right} at {y},{x}: {g} vs {r}"
                );
                if r == 1.0 {
                    assert_eq!(
                        g.to_bits(),
                        1.0f32.to_bits(),
                        "boundary weight must be exactly 1"
                    );
                }
                max_err = max_err.max(err);
            }
        }
        mix_f32(hash, &got);
    }
    max_err
}

/// Partition of unity: periodic Hanning halves sum to one, both for a bare window and
/// for a full overlapping tile grid with boundary-aware edge tiles.
fn check_partition_of_unity(rng: &mut Rng) {
    for _ in 0..40 {
        let (h, w) = (2 * rng.next_usize(1, 24), 2 * rng.next_usize(1, 24));
        let win = boundary_aware_window(h, w, false, false, false, false);
        for y in 0..h / 2 {
            for x in 0..w / 2 {
                let sum = win[y * w + x]
                    + win[(y + h / 2) * w + x]
                    + win[y * w + x + w / 2]
                    + win[(y + h / 2) * w + x + w / 2];
                assert!(
                    (f64::from(sum) - 1.0).abs() <= TOL * 2.0,
                    "window quarter sum {h}x{w}: {sum}"
                );
            }
        }
    }
    for _ in 0..30 {
        let tile = 2 * rng.next_usize(1, 16);
        let half = tile / 2;
        let (steps_y, steps_x) = (rng.next_usize(1, 5), rng.next_usize(1, 5));
        let (height, width) = (tile + steps_y * half, tile + steps_x * half);
        let ys = tile_positions(height, tile, half);
        let xs = tile_positions(width, tile, half);
        assert_eq!(ys.len(), steps_y + 1);
        assert_eq!(xs.len(), steps_x + 1);
        let mut canvas = vec![0.0f32; height * width];
        for (yi, &y0) in ys.iter().enumerate() {
            for (xi, &x0) in xs.iter().enumerate() {
                let win = boundary_aware_window(
                    tile,
                    tile,
                    yi == 0,
                    yi + 1 == ys.len(),
                    xi == 0,
                    xi + 1 == xs.len(),
                );
                for ty in 0..tile {
                    for tx in 0..tile {
                        canvas[(y0 + ty) * width + x0 + tx] += win[ty * tile + tx];
                    }
                }
            }
        }
        for (i, v) in canvas.iter().enumerate() {
            assert!(
                (f64::from(*v) - 1.0).abs() <= 1e-5,
                "tile-grid weight sum {height}x{width} tile {tile} at {i}: {v}"
            );
        }
    }
}

fn run_pass(seed: u64) -> (u64, f64, f64) {
    let mut rng = Rng(seed);
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    check_tiles(&mut rng, &mut hash);
    check_padding(&mut rng, &mut hash);
    let bicubic_err = check_bicubic(&mut rng, &mut hash);
    let window_err = check_windows(&mut rng, &mut hash);
    check_partition_of_unity(&mut rng);
    (hash, bicubic_err, window_err)
}

fn main() {
    let baseline_live = LIVE.load(Relaxed);

    // Two consecutive independent passes with different seeds, then the first seed again:
    // identical checksums prove no state leaks between calls.
    let (first, bicubic_err, window_err) = run_pass(0x1d2c_3b4a_5968_7786);
    assert_eq!(
        LIVE.load(Relaxed),
        baseline_live,
        "pass 1 leaked live bytes"
    );
    let (second, bicubic_err2, window_err2) = run_pass(0x8f7e_6d5c_4b3a_2910);
    assert_eq!(
        LIVE.load(Relaxed),
        baseline_live,
        "pass 2 leaked live bytes"
    );
    assert_ne!(first, second, "passes must be independent");
    let (again, _, _) = run_pass(0x1d2c_3b4a_5968_7786);
    assert_eq!(first, again, "results depend on prior calls");
    assert_eq!(
        LIVE.load(Relaxed),
        baseline_live,
        "pass 3 leaked live bytes"
    );
    assert!(bicubic_err.max(bicubic_err2) <= TOL && window_err.max(window_err2) <= TOL);

    // Dedicated allocation measurement over one fixed workload covering all four functions.
    let mut rng = Rng(0x5eed_1234_abcd_ef01);
    let small: Vec<f32> = (0..20 * 30 * 3).map(|_| rng.next_f32(0.0, 1.0)).collect();
    let image: Vec<f32> = (0..32 * 40 * 3).map(|_| rng.next_f32(0.0, 1.0)).collect();
    let before_live = LIVE.load(Relaxed);
    let before = BYTES.load(Relaxed);
    let positions = black_box(tile_positions(
        black_box(2000),
        black_box(256),
        black_box(96),
    ));
    let padded = black_box(pad_to_min_tile_rgb(
        black_box(&small),
        black_box(20),
        black_box(30),
        black_box(48),
    ));
    let resized = black_box(bicubic_resize_channels_f32_seq::<3>(
        black_box(&image),
        black_box(32),
        black_box(40),
        black_box(64),
        black_box(72),
    ));
    let window = black_box(boundary_aware_window(
        black_box(48),
        black_box(48),
        black_box(true),
        black_box(false),
        black_box(false),
        black_box(true),
    ));
    let alloc_bytes = BYTES.load(Relaxed) - before;
    black_box((&positions, &padded, &resized, &window));
    drop((positions, padded, resized, window));
    assert_eq!(
        LIVE.load(Relaxed),
        before_live,
        "live heap bytes leaked in the measured workload"
    );

    println!("{alloc_bytes}");
}
