//! Allocation counts for the exact Beta codebook builder used by TurboQuant.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[allow(dead_code)]
#[path = "../../crates/pmetal-runtime/src/turboquant/codebook.rs"]
mod codebook;
use codebook::build_beta_codebook;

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

/// Independent reference Lloyd-Max solver for `f(x) ∝ (1 - x²)^((dim - 3) / 2)`
/// over `[-half, half]` using a direct midpoint quadrature.
fn reference_codebook(dim: usize, bits: u8) -> Vec<f64> {
    let k = 1usize << bits;
    let alpha = (dim as f64 - 3.0) / 2.0;
    let sigma = 1.0 / (dim as f64).sqrt();
    let half = (12.0 * sigma).min(1.0);
    let n = 1usize << 18;
    let step = 2.0 * half / n as f64;

    let mut xs = Vec::with_capacity(n);
    let mut ws = Vec::with_capacity(n);
    let mut total = 0.0;
    for i in 0..n {
        let x = -half + (i as f64 + 0.5) * step;
        let w = (1.0 - x * x).max(0.0).powf(alpha);
        xs.push(x);
        ws.push(w);
        total += w;
    }

    // Equal-probability initial centroids.
    let mut centroids = Vec::with_capacity(k);
    let mut cum = 0.0;
    let mut bucket = 0usize;
    let mut cell_mass = 0.0;
    let mut cell_first = 0.0;
    for i in 0..n {
        let w = ws[i] / total;
        cum += w;
        cell_mass += w;
        cell_first += w * xs[i];
        let target = (bucket + 1) as f64 / k as f64;
        if cum >= target || i + 1 == n {
            centroids.push(cell_first / cell_mass);
            bucket += 1;
            cell_mass = 0.0;
            cell_first = 0.0;
            if bucket == k {
                break;
            }
        }
    }

    let tol = 1e-10 * sigma;
    let mut mass = vec![0.0f64; k];
    let mut first = vec![0.0f64; k];
    for _ in 0..20_000 {
        mass.fill(0.0);
        first.fill(0.0);
        let mut idx = 0usize;
        for i in 0..n {
            let x_lo = -half + i as f64 * step;
            let x_hi = x_lo + step;
            let w = ws[i];
            let mut cur_lo = x_lo;
            while idx + 1 < k {
                let bound = 0.5 * (centroids[idx] + centroids[idx + 1]);
                if bound >= x_hi {
                    break;
                }
                if bound > cur_lo {
                    let frac = (bound - cur_lo) / step;
                    let mid = 0.5 * (cur_lo + bound);
                    mass[idx] += w * frac;
                    first[idx] += w * frac * mid;
                    cur_lo = bound;
                }
                idx += 1;
            }
            let frac = (x_hi - cur_lo) / step;
            let mid = 0.5 * (cur_lo + x_hi);
            mass[idx] += w * frac;
            first[idx] += w * frac * mid;
        }
        let mut max_delta = 0.0f64;
        let mut next = centroids.clone();
        for b in 0..k {
            if mass[b] > 0.0 {
                next[b] = first[b] / mass[b];
            }
        }
        for b in 0..k / 2 {
            let m = k - 1 - b;
            let sym = 0.5 * (next[m] - next[b]);
            next[b] = -sym;
            next[m] = sym;
        }
        for (a, b) in next.iter().zip(&centroids) {
            max_delta = max_delta.max((a - b).abs());
        }
        centroids = next;
        if max_delta < tol {
            break;
        }
    }

    centroids
}

/// Independent check of Lloyd-Max fixed-point residual and normalised distortion.
fn oracle_metrics(cb: &[f32], dim: usize) -> (f64, f64) {
    let alpha = (dim as f64 - 3.0) / 2.0;
    let sigma = 1.0 / (dim as f64).sqrt();
    let half = (12.0 * sigma).min(1.0);
    let n = 1usize << 18;
    let step = 2.0 * half / n as f64;
    let k = cb.len();
    let mut mass = vec![0.0f64; k];
    let mut first = vec![0.0f64; k];
    let mut second = vec![0.0f64; k];
    let mut total = 0.0;
    let mut idx = 0usize;
    for i in 0..n {
        let x = -half + (i as f64 + 0.5) * step;
        while idx + 1 < k && (x - f64::from(cb[idx])).abs() > (x - f64::from(cb[idx + 1])).abs() {
            idx += 1;
        }
        let w = (1.0 - x * x).max(0.0).powf(alpha);
        total += w;
        mass[idx] += w;
        first[idx] += w * x;
        second[idx] += w * x * x;
    }
    let var = 1.0 / dim as f64;
    let mut dist = 0.0;
    let mut residual = 0.0f64;
    for (j, &c) in cb.iter().enumerate() {
        let c = f64::from(c);
        dist += second[j] - 2.0 * c * first[j] + c * c * mass[j];
        if mass[j] > 0.0 {
            residual = residual.max((c - first[j] / mass[j]).abs());
        }
    }
    (dist / total / var, residual / sigma)
}

fn check_codebook(cb: &[f32], expected: &[f64], dim: usize, bits: u8) {
    let n = 1usize << bits;
    assert_eq!(cb.len(), n, "dim={dim} bits={bits}: wrong length");
    assert!(
        cb.iter().all(|v| v.is_finite() && (-1.0..=1.0).contains(v)),
        "dim={dim} bits={bits}: non-finite or out-of-range centroid"
    );
    assert!(
        cb.windows(2).all(|w| w[0] < w[1]),
        "dim={dim} bits={bits}: centroids not strictly increasing"
    );
    for i in 0..n / 2 {
        assert_eq!(
            cb[i],
            -cb[n - 1 - i],
            "dim={dim} bits={bits}: asymmetry at {i}: {} vs {}",
            cb[i],
            cb[n - 1 - i]
        );
    }

    let sigma = 1.0 / (dim as f64).sqrt();
    for (i, (&got, &exp)) in cb.iter().zip(expected.iter()).enumerate() {
        let err = (f64::from(got) - exp).abs() / sigma;
        assert!(
            err <= 1e-4,
            "dim={dim} bits={bits}: centroid[{i}] drifted {err:.6} sigma ({got} vs {exp})"
        );
    }

    let (_dist, residual) = oracle_metrics(cb, dim);
    assert!(
        residual <= 1e-4,
        "dim={dim} bits={bits}: Lloyd-Max residual {residual:.6} sigma exceeds 1e-4"
    );
}

fn run_pair(dim: usize, bits: u8, expected: &[f64]) -> usize {
    let live0 = LIVE.load(Relaxed);
    let start1 = BYTES.load(Relaxed);
    let cb1 = black_box(build_beta_codebook(black_box(dim), black_box(bits)));
    let cost1 = BYTES.load(Relaxed) - start1;
    let kept1 = (cb1.capacity() * size_of::<f32>()) as isize;
    assert_eq!(
        LIVE.load(Relaxed) - live0,
        kept1,
        "dim={dim} bits={bits}: live bytes leaked during run 1"
    );

    let live1 = LIVE.load(Relaxed);
    let start2 = BYTES.load(Relaxed);
    let cb2 = black_box(build_beta_codebook(black_box(dim), black_box(bits)));
    let cost2 = BYTES.load(Relaxed) - start2;
    let kept2 = (cb2.capacity() * size_of::<f32>()) as isize;
    assert_eq!(
        LIVE.load(Relaxed) - live1,
        kept2,
        "dim={dim} bits={bits}: live bytes leaked during run 2"
    );

    assert_eq!(
        cb1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        cb2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "dim={dim} bits={bits}: non-deterministic output across independent runs"
    );
    check_codebook(&cb1, expected, dim, bits);
    check_codebook(&cb2, expected, dim, bits);
    drop(cb2);
    drop(cb1);
    assert_eq!(
        LIVE.load(Relaxed),
        live0,
        "dim={dim} bits={bits}: live bytes did not return to baseline after drop"
    );

    assert_eq!(
        cost1, cost2,
        "dim={dim} bits={bits}: allocation count changed across independent runs ({cost1} vs {cost2}); hidden caching is disallowed"
    );

    cost1 + cost2
}

fn main() {
    let cases = [(64usize, 2u8), (128, 3), (128, 4)];
    let references: Vec<_> = cases
        .iter()
        .map(|&(dim, bits)| reference_codebook(dim, bits))
        .collect();

    let mut score = 0usize;
    for (&(dim, bits), expected) in cases.iter().zip(references.iter()) {
        score += run_pair(dim, bits, expected);
    }
    println!("{{\"score\":{score}}}");
}
