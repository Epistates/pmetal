//! Check `dynamic_plan.rs` (dynamic quantization planning math) against an
//! independent reference oracle and measure the heap bytes it requests.
//!
//! Usage: `probe SEED`. Prints `{"alloc_bytes":N,"max_kld_err":E}` where
//! `alloc_bytes` is the bytes requested from the allocator inside solution
//! calls during one pass, and `max_kld_err` is the worst error of the KL-type
//! metrics (logit mean/max KL, reconstruction loss) against the f64 oracle,
//! absolute below magnitude 1 and relative above it.
//!
//! Discrete outputs (errors and their messages, argmax flips, layer indices,
//! name flags, rankings, thresholds, tensor sums, budget tiers and scores)
//! must match the oracle exactly or the probe panics. Two independent passes
//! over the same seed must agree bit for bit and leave no live heap bytes.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

#[allow(dead_code)]
#[path = "../../crates/pmetal-gguf/src/dynamic_plan.rs"]
mod plan;

struct Counter;
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicUsize = AtomicUsize::new(0);
static MEASURE: AtomicBool = AtomicBool::new(false);

#[global_allocator]
static MEMORY: Counter = Counter;

unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if MEASURE.load(Relaxed) {
            BYTES.fetch_add(layout.size(), Relaxed);
        }
        LIVE.fetch_add(layout.size(), Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if MEASURE.load(Relaxed) {
            BYTES.fetch_add(size, Relaxed);
        }
        LIVE.fetch_sub(layout.size(), Relaxed);
        LIVE.fetch_add(size, Relaxed);
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

// ---------------------------------------------------------------------------
// Deterministic inputs
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }

    /// Roughly standard normal (Irwin-Hall with four terms, rescaled).
    fn normal(&mut self) -> f64 {
        (self.unit() + self.unit() + self.unit() + self.unit() - 2.0) * 1.732
    }

    fn chance(&mut self, p: f64) -> bool {
        self.unit() < p
    }

    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }
}

// ---------------------------------------------------------------------------
// Pass bookkeeping
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
struct PassResult {
    digest: u64,
    max_err_bits: u64,
    alloc_bytes: usize,
}

struct Ctx {
    digest: u64,
    max_err: f64,
    alloc_bytes: usize,
}

impl Ctx {
    fn new() -> Self {
        Self {
            digest: 0xcbf2_9ce4_8422_2325,
            max_err: 0.0,
            alloc_bytes: 0,
        }
    }

    /// Run one solution call, counting the bytes it asks the allocator for.
    fn call<R>(&mut self, f: impl FnOnce() -> R) -> R {
        let before = BYTES.load(Relaxed);
        MEASURE.store(true, Relaxed);
        let out = black_box(f());
        MEASURE.store(false, Relaxed);
        self.alloc_bytes += BYTES.load(Relaxed) - before;
        out
    }

    fn mix(&mut self, x: u64) {
        for b in x.to_le_bytes() {
            self.digest ^= u64::from(b);
            self.digest = self.digest.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    /// Record the error of a KL-type metric. Non-finite values must agree
    /// exactly (both `+inf`, say); finite ones contribute
    /// `|got - want| / max(1, |want|)`.
    fn kld(&mut self, got: f64, want: f64, what: &str) {
        self.mix(got.to_bits());
        if !got.is_finite() || !want.is_finite() {
            let same = (got.is_nan() && want.is_nan()) || got == want;
            assert!(same, "{what}: got {got:e}, oracle {want:e}");
            return;
        }
        let err = (got - want).abs() / want.abs().max(1.0);
        if err > self.max_err || err.is_nan() {
            self.max_err = err;
        }
    }

    fn finish(self) -> PassResult {
        PassResult {
            digest: self.digest,
            max_err_bits: self.max_err.to_bits(),
            alloc_bytes: self.alloc_bytes,
        }
    }
}

/// Compensated (Neumaier) summation, so the oracle does not share the
/// solution's rounding.
#[derive(Default)]
struct Sum {
    s: f64,
    c: f64,
}

impl Sum {
    fn add(&mut self, x: f64) {
        let t = self.s + x;
        if self.s.abs() >= x.abs() {
            self.c += (self.s - t) + x;
        } else {
            self.c += (x - t) + self.s;
        }
        self.s = t;
    }

    fn get(&self) -> f64 {
        if self.s.is_finite() {
            self.s + self.c
        } else {
            self.s
        }
    }
}

// ---------------------------------------------------------------------------
// Oracle: logit KL divergence and top-1 flips
// ---------------------------------------------------------------------------

struct RefKld {
    mean_kl: f64,
    max_kl: f64,
    flips: usize,
    positions: usize,
}

fn ref_logit_kld(r: &[f32], q: &[f32], vocab: usize) -> Result<RefKld, String> {
    if vocab == 0 {
        return Err(String::from("vocab_size must be positive"));
    }
    if r.len() != q.len() {
        return Err(format!(
            "logit length mismatch: ref={} vs quant={}",
            r.len(),
            q.len()
        ));
    }
    if r.is_empty() || r.len() % vocab != 0 {
        return Err(format!(
            "logit buffer length {} must be a positive multiple of vocab_size {}",
            r.len(),
            vocab
        ));
    }
    let positions = r.len() / vocab;
    let mut total = Sum::default();
    let mut max_kl = 0.0f64;
    let mut flips = 0usize;
    for (pos, (rr, qq)) in r.chunks(vocab).zip(q.chunks(vocab)).enumerate() {
        // Maxima ignore NaN; the argmax is the first index holding the max.
        let rm = rr
            .iter()
            .map(|&v| f64::from(v))
            .fold(f64::NEG_INFINITY, f64::max);
        let qm = qq
            .iter()
            .map(|&v| f64::from(v))
            .fold(f64::NEG_INFINITY, f64::max);
        if !(rm.is_finite() && qm.is_finite()) {
            return Err(format!("non-finite logits at position {pos}"));
        }
        let ra = rr.iter().position(|&v| f64::from(v) == rm).unwrap_or(0);
        let qa = qq.iter().position(|&v| f64::from(v) == qm).unwrap_or(0);
        if ra != qa {
            flips += 1;
        }
        let mut rs = Sum::default();
        let mut qs = Sum::default();
        for j in 0..vocab {
            rs.add((f64::from(rr[j]) - rm).exp());
            qs.add((f64::from(qq[j]) - qm).exp());
        }
        let rl = rm + rs.get().ln();
        let ql = qm + qs.get().ln();
        let mut kl = Sum::default();
        for j in 0..vocab {
            let lp = f64::from(rr[j]) - rl;
            let p = lp.exp();
            if p > 0.0 {
                let lq = f64::from(qq[j]) - ql;
                kl.add(p * (lp - lq));
            }
        }
        let mut kl = kl.get();
        if kl.is_nan() || kl < 0.0 {
            kl = 0.0;
        }
        total.add(kl);
        if kl > max_kl {
            max_kl = kl;
        }
    }
    Ok(RefKld {
        mean_kl: total.get() / positions as f64,
        max_kl,
        flips,
        positions,
    })
}

fn check_kld(ctx: &mut Ctx, r: &[f32], q: &[f32], vocab: usize, what: &str) {
    let got = ctx.call(|| plan::logit_kld(black_box(r), black_box(q), black_box(vocab)));
    let want = ref_logit_kld(r, q, vocab);
    match (got, want) {
        (Err(g), Err(w)) => {
            assert_eq!(g, w, "{what}: error message");
            for b in g.bytes() {
                ctx.mix(u64::from(b));
            }
        }
        (Ok(g), Ok(w)) => {
            assert_eq!(g.num_positions, w.positions, "{what}: num_positions");
            let rate = w.flips as f64 / w.positions as f64;
            assert_eq!(
                g.top1_flip_rate.to_bits(),
                rate.to_bits(),
                "{what}: top1_flip_rate {} vs {}",
                g.top1_flip_rate,
                rate
            );
            ctx.mix(g.num_positions as u64);
            ctx.mix(g.top1_flip_rate.to_bits());
            ctx.kld(g.mean_kl, w.mean_kl, &format!("{what}: mean_kl"));
            ctx.kld(g.max_kl, w.max_kl, &format!("{what}: max_kl"));
        }
        (Ok(_), Err(w)) => panic!("{what}: expected error {w:?}"),
        (Err(g), Ok(_)) => panic!("{what}: unexpected error {g:?}"),
    }
}

/// Logits for `positions x vocab` in one of eight regimes.
fn logits(rng: &mut Rng, positions: usize, vocab: usize, regime: usize) -> (Vec<f32>, Vec<f32>) {
    let n = positions * vocab;
    let mut r = Vec::with_capacity(n);
    let mut q = Vec::with_capacity(n);
    for _ in 0..positions {
        let row = r.len();
        match regime {
            // Peaked: one dominant token, small quantization noise.
            0 => {
                let spike = rng.below(vocab);
                for j in 0..vocab {
                    let mut v = rng.normal();
                    if j == spike {
                        v += 12.0;
                    }
                    r.push(v as f32);
                    q.push((v + 0.05 * rng.normal()) as f32);
                }
            }
            // Flat: nearly uniform, independent jitter (frequent flips).
            1 => {
                let c = rng.range(-3.0, 3.0);
                for _ in 0..vocab {
                    r.push((c + 1e-3 * rng.normal()) as f32);
                    q.push((c + 1e-3 * rng.normal()) as f32);
                }
            }
            // Near-identical: equal or one ulp apart.
            2 => {
                for _ in 0..vocab {
                    let v = (2.0 * rng.normal()) as f32;
                    r.push(v);
                    let w = match rng.below(3) {
                        0 => v,
                        1 => f32::from_bits(v.to_bits().wrapping_add(1)),
                        _ => f32::from_bits(v.to_bits().wrapping_sub(1)),
                    };
                    q.push(if w.is_finite() { w } else { v });
                }
            }
            // Masked vocabulary: shared -inf entries, one token always live.
            3 => {
                let keep = rng.below(vocab);
                for j in 0..vocab {
                    let v = 3.0 * rng.normal();
                    if j != keep && rng.chance(0.3) {
                        r.push(f32::NEG_INFINITY);
                        q.push(f32::NEG_INFINITY);
                    } else {
                        r.push(v as f32);
                        q.push((v + 0.2 * rng.normal()) as f32);
                    }
                }
            }
            // One-sided -inf: quant drops a live token (KL = +inf), or the
            // reference masks a token the quant keeps.
            4 => {
                let hole = rng.below(vocab);
                let side = rng.below(3);
                for j in 0..vocab {
                    let v = rng.normal();
                    let (mut a, mut b) = (v as f32, (v + 0.1 * rng.normal()) as f32);
                    if j == hole && vocab > 1 {
                        match side {
                            0 => b = f32::NEG_INFINITY,
                            1 => a = f32::NEG_INFINITY,
                            _ => {}
                        }
                    }
                    r.push(a);
                    q.push(b);
                }
            }
            // Large magnitude, occasionally extreme.
            5 => {
                for _ in 0..vocab {
                    let mut v = 1e4 * rng.normal();
                    if rng.chance(0.05) {
                        v = if rng.chance(0.5) { 1e30 } else { -1e30 };
                    }
                    r.push(v as f32);
                    q.push((v + 10.0 * rng.normal()) as f32);
                }
            }
            // Integer logits: argmax ties resolve to the first index.
            6 => {
                for _ in 0..vocab {
                    r.push(rng.below(3) as f32);
                    q.push(rng.below(3) as f32);
                }
            }
            // Unrelated distributions.
            _ => {
                for _ in 0..vocab {
                    r.push((4.0 * rng.normal()) as f32);
                    q.push((4.0 * rng.normal()) as f32);
                }
            }
        }
        debug_assert_eq!(r.len(), row + vocab);
    }
    (r, q)
}

fn kld_section(ctx: &mut Ctx, rng: &mut Rng) {
    const VOCABS: [usize; 10] = [1, 2, 3, 5, 8, 16, 33, 64, 128, 257];
    for regime in 0..8 {
        for k in 0..4 {
            let vocab = *rng.pick(&VOCABS);
            let positions = 1 + rng.below(8);
            let (r, q) = logits(rng, positions, vocab, regime);
            check_kld(ctx, &r, &q, vocab, &format!("kld regime {regime} case {k}"));
            // Self-comparison is exactly zero KL with no flips.
            check_kld(
                ctx,
                &r,
                &r,
                vocab,
                &format!("kld self regime {regime} case {k}"),
            );
        }
    }

    // Validation failures, with their exact messages.
    let vocab = 2 + rng.below(30);
    let (r, q) = logits(rng, 3, vocab, 0);
    check_kld(ctx, &r, &q, 0, "kld vocab 0");
    check_kld(ctx, &[], &[], 0, "kld empty vocab 0");
    check_kld(ctx, &r, &q[..q.len() - 1], vocab, "kld length mismatch");
    check_kld(ctx, &r[1..], &q, vocab, "kld length mismatch rev");
    check_kld(ctx, &[], &[], vocab, "kld empty");
    check_kld(ctx, &r[1..], &q[1..], vocab, "kld not a multiple");
    // A dead row at a random position (all -inf, +inf max, or all NaN).
    for (k, bad) in [f32::NEG_INFINITY, f32::INFINITY, f32::NAN]
        .into_iter()
        .enumerate()
    {
        for side in 0..2 {
            let (mut r, mut q) = logits(rng, 4, vocab, 0);
            let pos = rng.below(4);
            let row = if side == 0 { &mut r } else { &mut q };
            if bad == f32::INFINITY {
                row[pos * vocab + rng.below(vocab)] = bad;
            } else {
                row[pos * vocab..(pos + 1) * vocab].fill(bad);
            }
            check_kld(ctx, &r, &q, vocab, &format!("kld dead row {k} side {side}"));
        }
    }
}

// ---------------------------------------------------------------------------
// Oracle: reconstruction loss
// ---------------------------------------------------------------------------

fn ref_reconstruction_loss(a: &[f32], b: &[f32], weights: Option<(&[f32], usize, usize)>) -> f64 {
    if a.is_empty() {
        return 0.0;
    }
    let (mut e, mut oo, mut ob, mut bb) = (
        Sum::default(),
        Sum::default(),
        Sum::default(),
        Sum::default(),
    );
    for i in 0..a.len() {
        let w = match weights {
            None => 1.0,
            Some((ws, per_row, rows_per_slice)) => {
                let row = i / per_row;
                let col = i - row * per_row;
                f64::from(ws[(row / rows_per_slice) * per_row + col])
            }
        };
        let (x, y) = (f64::from(a[i]), f64::from(b[i]));
        let d = x - y;
        e.add(w * d * d);
        oo.add(w * x * x);
        ob.add(w * x * y);
        bb.add(w * y * y);
    }
    let (e, oo, ob, bb) = (e.get(), oo.get(), ob.get(), bb.get());
    let nrmse = if oo > 0.0 { (e / oo).sqrt() } else { 0.0 };
    let cos = if oo > 0.0 && bb > 0.0 {
        ob / (oo.sqrt() * bb.sqrt())
    } else {
        1.0
    };
    nrmse + (1.0 - cos)
}

fn recon_section(ctx: &mut Ctx, rng: &mut Rng) {
    for k in 0..24 {
        let per_row = *rng.pick(&[1usize, 3, 4, 16, 32]);
        let slices = 1 + rng.below(4);
        let rows_per_slice = 1 + rng.below(6);
        let n = per_row * slices * rows_per_slice;
        let scale = *rng.pick(&[1e-3, 0.02, 1.0, 300.0]);
        let mut a: Vec<f32> = (0..n).map(|_| (scale * rng.normal()) as f32).collect();
        let step = scale * rng.range(0.01, 0.5);
        let mut b: Vec<f32> = a
            .iter()
            .map(|&x| ((f64::from(x) / step).round() * step) as f32)
            .collect();
        match k % 8 {
            0 => a.fill(0.0),                         // no energy to lose
            1 => b.fill(0.0),                         // everything lost
            2 => b.iter_mut().for_each(|v| *v = -*v), // direction flipped
            3 => b.copy_from_slice(&a),               // perfect
            4 => a[rng.below(n)] *= 40.0,             // outlier
            _ => {}
        }
        let weights: Vec<f32> = (0..slices * per_row)
            .map(|j| match k % 3 {
                0 => 0.0,
                1 => rng.range(0.0, 10.0) as f32,
                _ => {
                    if j % 2 == 0 {
                        1e6
                    } else {
                        1e-3
                    }
                }
            })
            .collect();
        let imp = plan::Importance {
            weights: &weights,
            n_per_row: per_row,
            rows_per_slice,
        };
        for i in 0..n {
            if i % 7 == 0 {
                let got = ctx.call(|| black_box(&imp).at(black_box(i)));
                let row = i / per_row;
                let want = weights[(row / rows_per_slice) * per_row + i % per_row];
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "Importance::at({i}) case {k}"
                );
            }
        }
        let got = ctx.call(|| plan::reconstruction_loss(black_box(&a), black_box(&b), None));
        let want = ref_reconstruction_loss(&a, &b, None);
        ctx.kld(got, want, &format!("reconstruction case {k}"));
        let got = ctx.call(|| plan::reconstruction_loss(black_box(&a), black_box(&b), Some(&imp)));
        let want = ref_reconstruction_loss(&a, &b, Some((&weights, per_row, rows_per_slice)));
        ctx.kld(got, want, &format!("weighted reconstruction case {k}"));
    }
    let got = ctx.call(|| plan::reconstruction_loss(black_box(&[]), black_box(&[]), None));
    assert_eq!(got.to_bits(), 0.0f64.to_bits(), "empty reconstruction");
    let one = [rng.normal() as f32];
    let other = [rng.normal() as f32];
    let got = ctx.call(|| plan::reconstruction_loss(black_box(&one), black_box(&other), None));
    ctx.kld(
        got,
        ref_reconstruction_loss(&one, &other, None),
        "one-element reconstruction",
    );
}

// ---------------------------------------------------------------------------
// Oracle: importance sums, ranking and thresholds
// ---------------------------------------------------------------------------

fn ref_tensor_importance(values: &[f32]) -> f32 {
    // `Iterator::sum` for floats starts from -0.0 and adds in order.
    let mut s = -0.0f32;
    for &v in values {
        s += v;
    }
    s
}

/// Stable insertion sort, highest score first (scores are never NaN here).
fn ref_rank<'a>(items: &[(&'a str, f32)]) -> Vec<(&'a str, f32)> {
    let mut out: Vec<(&'a str, f32)> = Vec::with_capacity(items.len());
    for &item in items {
        let mut at = out.len();
        while at > 0 && out[at - 1].1 < item.1 {
            at -= 1;
        }
        out.insert(at, item);
    }
    out
}

fn ref_threshold(ranked: &[(&str, f32)], p: f32) -> f32 {
    let n = ranked.len();
    if n == 0 || p.is_nan() || p.is_infinite() || p <= 0.0 {
        return f32::INFINITY;
    }
    if p >= 1.0 {
        return ranked[n - 1].1;
    }
    // Smallest integer k with k >= n * p, the product rounded to f32.
    let x = n as f32 * p;
    let mut k = 0usize;
    while (k as f32) < x {
        k += 1;
    }
    ranked[k.max(1).min(n) - 1].1
}

fn threshold_section(ctx: &mut Ctx, rng: &mut Rng) {
    // Tensor importance: the f32 sum, including empty and signed-zero inputs.
    let fixed: [&[f32]; 6] = [
        &[],
        &[-0.0],
        &[0.0],
        &[-0.0, -0.0],
        &[1e30, -1e30, 1.0],
        &[3.5],
    ];
    for values in fixed {
        let got = ctx.call(|| plan::tensor_importance(black_box(values)));
        let want = ref_tensor_importance(values);
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "tensor_importance {values:?}"
        );
        ctx.mix(u64::from(got.to_bits()));
    }
    for k in 0..12 {
        let n = *rng.pick(&[0usize, 1, 2, 7, 64, 255, 1000]);
        let values: Vec<f32> = (0..n)
            .map(|_| (rng.unit() * rng.unit() * 100.0) as f32)
            .collect();
        let got = ctx.call(|| plan::tensor_importance(black_box(&values)));
        let want = ref_tensor_importance(&values);
        assert_eq!(got.to_bits(), want.to_bits(), "tensor_importance case {k}");
        ctx.mix(u64::from(got.to_bits()));
    }

    let percentiles_fixed = [
        0.0f32,
        -0.0,
        -0.5,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1.0,
        1.5,
        1e-9,
        0.1,
        0.2,
        0.25,
        0.3,
        0.5,
        0.75,
        0.999_999_9,
    ];
    for k in 0..14 {
        let n = match k {
            0 => 0,
            1 => 1,
            2 => 2,
            3..=10 => 3 + rng.below(40),
            _ => 200 + rng.below(250),
        };
        let names: Vec<String> = (0..n)
            .map(|i| format!("t{i}.{}", rng.below(1000)))
            .collect();
        // Few distinct scores so quantile boundaries land on ties; signed
        // zeros compare equal and must keep their order.
        let palette: Vec<f32> = match k % 3 {
            0 => vec![0.0, -0.0, 1.0, 2.0, 2.0, 5.0],
            1 => vec![f32::INFINITY, 3.0, -1.0, f32::NEG_INFINITY, 0.5],
            _ => (0..n.max(1)).map(|_| rng.range(0.0, 1e4) as f32).collect(),
        };
        let mut items: Vec<(&str, f32)> = names
            .iter()
            .map(|name| (name.as_str(), *rng.pick(&palette)))
            .collect();
        let want = ref_rank(&items);
        ctx.call(|| plan::sort_by_importance_desc(black_box(&mut items)));
        assert_eq!(items.len(), want.len());
        for (i, (g, w)) in items.iter().zip(&want).enumerate() {
            assert!(
                std::ptr::eq(g.0, w.0) && g.1.to_bits() == w.1.to_bits(),
                "ranking case {k} position {i}: {g:?} vs {w:?}"
            );
            ctx.mix(g.1.to_bits().into());
        }
        let mut ps: Vec<f32> = percentiles_fixed.to_vec();
        if n > 0 {
            for _ in 0..6 {
                // Exact k/n boundaries and their f32 neighbours.
                let c = (1 + rng.below(n)) as f32 / n as f32;
                ps.push(c);
                ps.push(f32::from_bits(c.to_bits() + 1));
                ps.push(f32::from_bits(c.to_bits() - 1));
            }
        }
        ps.push(rng.unit() as f32);
        for p in ps {
            let got = ctx.call(|| plan::importance_threshold(black_box(&items), black_box(p)));
            let want = ref_threshold(&want, p);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "threshold case {k} n={n} p={p:e}: {got} vs {want}"
            );
            ctx.mix(got.to_bits().into());
        }
    }
}

// ---------------------------------------------------------------------------
// Oracle: tensor-name classification
// ---------------------------------------------------------------------------

fn has(hay: &str, needle: &str) -> bool {
    let (h, n) = (hay.as_bytes(), needle.as_bytes());
    (0..=h.len().saturating_sub(n.len())).any(|i| h.len() >= n.len() && &h[i..i + n.len()] == n)
}

fn ref_is_critical(name: &str) -> bool {
    const EXACT: [&str; 2] = ["output.weight", "output_norm.weight"];
    const SUFFIX: [&str; 2] = [".output.weight", ".output_norm.weight"];
    const SUBSTR: [&str; 6] = [
        "lm_head",
        "token_embd",
        "embed_tokens",
        "wte",
        "final_norm",
        "ln_f",
    ];
    EXACT.contains(&name)
        || SUFFIX.iter().any(|s| {
            name.len() >= s.len() && &name.as_bytes()[name.len() - s.len()..] == s.as_bytes()
        })
        || SUBSTR.iter().any(|s| has(name, s))
}

fn ref_is_attention(name: &str) -> bool {
    const SUBSTR: [&str; 6] = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "self_attn",
        "attention",
    ];
    SUBSTR.iter().any(|s| has(name, s)) || (has(name, "attn_") && !has(name, "norm"))
}

fn ref_layer_index(name: &str) -> Option<usize> {
    let h = name.as_bytes();
    for pat in ["layers.", "layer.", "blk.", "h.", "blocks."] {
        let p = pat.as_bytes();
        // Only the first occurrence of each pattern counts.
        let Some(at) = (0..h.len()).find(|&i| h.len() - i >= p.len() && &h[i..i + p.len()] == p)
        else {
            continue;
        };
        let rest = &h[at + p.len()..];
        let Some(dot) = rest.iter().position(|&c| c == b'.') else {
            continue;
        };
        let mut digits = &rest[..dot];
        if digits.first() == Some(&b'+') {
            digits = &digits[1..];
        }
        if digits.is_empty() || !digits.iter().all(u8::is_ascii_digit) {
            continue;
        }
        let mut v = 0usize;
        let mut ok = true;
        for &d in digits {
            match v
                .checked_mul(10)
                .and_then(|x| x.checked_add(usize::from(d - b'0')))
            {
                Some(x) => v = x,
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            return Some(v);
        }
    }
    None
}

const GGUF_SUFFIX: [&str; 12] = [
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_output",
    "attn_norm",
    "attn_q_norm",
    "ffn_up",
    "ffn_down",
    "ffn_gate",
    "ffn_norm",
    "ffn_gate_exps",
    "ffn_down_shexp",
];
const HF_SUFFIX: [&str; 11] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
    "input_layernorm",
    "post_attention_layernorm",
    "attention.wqkv",
    "block_sparse_moe.experts.3.w1",
];
const FIXED_NAMES: [&str; 37] = [
    "output.weight",
    "output_norm.weight",
    "token_embd.weight",
    "rope_freqs.weight",
    "lm_head.weight",
    "model.embed_tokens.weight",
    "model.norm.weight",
    "transformer.wte.weight",
    "transformer.ln_f.weight",
    "model.final_norm.weight",
    "blk.3.attn_output.weight",
    "x.output.weight",
    "x.output_norm.weight",
    "output.weight.bak",
    "swte.bias",
    "blk.5",
    "blk..x",
    "blk.+7.x",
    "blk.-1.x",
    "blk.007.attn_q.weight",
    "blk.18446744073709551615.x",
    "blk.18446744073709551616.x",
    "layers.abc.blk.4.x",
    "graph.3.x",
    "model.layers.2",
    "blk.\u{663}.x",
    "\u{e9}.blk.1.ffn_up",
    "h.12.attn",
    "blocks.0.ff",
    "encoder.layer.11.attention.self.query.weight",
    "gpt_neox.layers.9.attention.query_key_value.weight",
    "vision.blocks.3.mlp.fc1",
    "model.layers.31.self_attn.q_norm.weight",
    "layer.",
    "",
    ".",
    "blk.+.x",
];

fn tensor_name(rng: &mut Rng) -> String {
    let layer = if rng.chance(0.9) {
        rng.below(96)
    } else {
        rng.next_u64() as u32 as usize
    };
    match rng.below(5) {
        0 | 1 => format!("blk.{layer}.{}.weight", rng.pick(&GGUF_SUFFIX)),
        2 => format!("model.layers.{layer}.{}.weight", rng.pick(&HF_SUFFIX)),
        3 => String::from(*rng.pick(&FIXED_NAMES)),
        _ => match rng.below(3) {
            0 => format!("transformer.h.{layer}.attn.c_attn.weight"),
            1 => format!("model.decoder.layers.{layer}.fc1.weight"),
            _ => format!("encoder.blocks.{layer}.attention.out"),
        },
    }
}

fn names_section(ctx: &mut Ctx, rng: &mut Rng) {
    let mut names: Vec<String> = FIXED_NAMES.iter().map(|s| String::from(*s)).collect();
    for _ in 0..160 {
        names.push(tensor_name(rng));
    }
    for name in &names {
        let crit = ctx.call(|| plan::is_critical_layer(black_box(name)));
        let attn = ctx.call(|| plan::is_attention_layer(black_box(name)));
        let idx = ctx.call(|| plan::extract_layer_index(black_box(name)));
        assert_eq!(crit, ref_is_critical(name), "is_critical_layer({name:?})");
        assert_eq!(attn, ref_is_attention(name), "is_attention_layer({name:?})");
        assert_eq!(idx, ref_layer_index(name), "extract_layer_index({name:?})");
        ctx.mix(u64::from(crit) | (u64::from(attn) << 1));
        ctx.mix(idx.map_or(u64::MAX, |v| v as u64));
    }
}

// ---------------------------------------------------------------------------
// Oracle: bits per element and the bit budget
// ---------------------------------------------------------------------------

/// `(bytes per block, elements per block)` of Q8_K, Q8_0, Q6_K, Q5_K, Q4_K,
/// Q4_0, IQ4_XS, Q3_K, Q2_K and F16.
const TIERS: [(usize, usize); 10] = [
    (292, 256),
    (34, 32),
    (210, 256),
    (176, 256),
    (144, 256),
    (18, 32),
    (136, 256),
    (110, 256),
    (84, 256),
    (2, 1),
];
const TIER_BITS: [f64; 10] = [9.125, 8.5, 6.5625, 5.5, 4.5, 4.5, 4.25, 3.4375, 2.625, 16.0];

fn ref_bits(t: u8) -> f64 {
    TIER_BITS[usize::from(t)]
}

#[derive(Clone)]
struct RefSlot {
    name: String,
    elements: Option<u64>,
    choice: u8,
    score: f64,
    candidates: Vec<(u8, f64)>,
}

fn ref_budget(slots: &mut [RefSlot], total_elements: u64, target_bpw: f32) -> Option<(f64, f64)> {
    if total_elements == 0 {
        return None;
    }
    let target = f64::from(target_bpw) * total_elements as f64;
    let mut total = -0.0f64;
    for s in slots.iter() {
        total += s.elements.unwrap_or(0) as f64 * ref_bits(s.choice);
    }
    // Eligible tensors in name order (selection sort; names are unique).
    let mut left: Vec<usize> = (0..slots.len())
        .filter(|&i| slots[i].elements.is_some() && !ref_is_critical(&slots[i].name))
        .collect();
    let mut order = Vec::with_capacity(left.len());
    while !left.is_empty() {
        let mut m = 0;
        for j in 1..left.len() {
            if slots[left[j]].name.as_bytes() < slots[left[m]].name.as_bytes() {
                m = j;
            }
        }
        order.push(left.remove(m));
    }
    while total > target {
        let mut best: Option<(f64, usize, usize)> = None;
        for &i in &order {
            let s = &slots[i];
            let n = s.elements.unwrap_or(0) as f64;
            for (c, &(t, score)) in s.candidates.iter().enumerate() {
                let saved = n * (ref_bits(s.choice) - ref_bits(t));
                if !(saved > 0.0) {
                    continue;
                }
                let ratio = (score - s.score).max(0.0) / saved;
                let better = match best {
                    None => true,
                    Some((r, ..)) => ratio < r,
                };
                if better {
                    best = Some((ratio, i, c));
                }
            }
        }
        let Some((_, i, c)) = best else { break };
        let (t, score) = slots[i].candidates[c];
        let saved =
            slots[i].elements.unwrap_or(0) as f64 * (ref_bits(slots[i].choice) - ref_bits(t));
        slots[i].choice = t;
        slots[i].score = score;
        total -= saved;
    }
    Some((total, target))
}

fn budget_case(rng: &mut Rng, k: usize) -> (Vec<RefSlot>, u64, f32) {
    let count = match k {
        0 => 0,
        1 => 1,
        _ => 2 + rng.below(36),
    };
    let ties = k % 4 == 1;
    let mut slots: Vec<RefSlot> = Vec::with_capacity(count);
    while slots.len() < count {
        let mut name = tensor_name(rng);
        if slots.iter().any(|s| s.name == name) {
            name.push_str(&format!(".dup{}", slots.len()));
        }
        let elements = match rng.below(10) {
            0 => None,
            1 => Some(0),
            _ => Some(256 * (1 + rng.below(64)) as u64),
        };
        let difficulty = rng.range(1e-4, 5e-2);
        let mut candidates: Vec<(u8, f64)> = (0..1 + rng.below(6))
            .map(|_| {
                let t = rng.below(TIERS.len()) as u8;
                let mut score = difficulty * (9.125 / ref_bits(t)).powi(2) + 1e-3 * rng.unit();
                if ties {
                    score = (score * 100.0).round() / 100.0;
                }
                (t, score)
            })
            .collect();
        if rng.chance(0.1) {
            candidates.clear();
        }
        let (choice, score) = match candidates.first() {
            Some(&(t, s)) if rng.chance(0.8) => (t, s),
            _ => (rng.below(TIERS.len()) as u8, rng.range(0.0, 0.02)),
        };
        slots.push(RefSlot {
            name,
            elements,
            choice,
            score,
            candidates,
        });
    }
    let mut total_elements: u64 = slots.iter().filter_map(|s| s.elements).sum();
    if k == 2 {
        for s in &mut slots {
            s.elements = None;
        }
        total_elements = 0;
    }
    if k % 5 == 3 {
        // Sizes recorded for tensors outside the map still count.
        total_elements += 256 * rng.below(32) as u64;
    }
    let current = if total_elements > 0 {
        slots
            .iter()
            .map(|s| s.elements.unwrap_or(0) as f64 * ref_bits(s.choice))
            .sum::<f64>()
            / total_elements as f64
    } else {
        0.0
    };
    let target = match k % 6 {
        0 => 0.5,                                      // unreachable: step to the floor
        1 => 32.0,                                     // already met
        2 => current as f32,                           // boundary
        3 => (current * rng.range(0.55, 0.95)) as f32, // mid
        4 => f32::NAN,                                 // never compares greater
        _ => rng.range(2.5, 7.0) as f32,               // anywhere
    };
    (slots, total_elements, target)
}

fn budget_section(ctx: &mut Ctx, rng: &mut Rng) {
    for (i, &(ts, bs)) in TIERS.iter().enumerate() {
        let got = ctx.call(|| plan::bits_per_element(black_box(ts), black_box(bs)));
        assert_eq!(
            got.to_bits(),
            TIER_BITS[i].to_bits(),
            "bits_per_element({ts}, {bs})"
        );
        ctx.mix(got.to_bits());
    }
    for _ in 0..8 {
        let (ts, bs) = (1 + rng.below(1 << 20), 1 + rng.below(1 << 12));
        let got = ctx.call(|| plan::bits_per_element(black_box(ts), black_box(bs)));
        let want = (ts as f64 * 8.0) / bs as f64;
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "bits_per_element({ts}, {bs})"
        );
        ctx.mix(got.to_bits());
    }

    for k in 0..24 {
        let (mut want, total_elements, target_bpw) = budget_case(rng, k);
        let given = want.clone();
        let mut slots: Vec<plan::BudgetSlot<'_, u8>> = given
            .iter()
            .map(|s| plan::BudgetSlot {
                name: &s.name,
                elements: s.elements,
                choice: s.choice,
                score: s.score,
                candidates: &s.candidates,
            })
            .collect();
        let got = ctx.call(|| {
            plan::enforce_bpw_budget(
                black_box(&mut slots),
                black_box(total_elements),
                black_box(target_bpw),
                ref_bits,
            )
        });
        let expected = ref_budget(&mut want, total_elements, target_bpw);
        match (got, expected) {
            (None, None) => ctx.mix(u64::MAX),
            (Some(g), Some((total, target))) => {
                let same = |a: f64, b: f64| a == b || (a.is_nan() && b.is_nan());
                assert!(
                    same(g.total_bits, total),
                    "budget case {k}: total_bits {} vs {total}",
                    g.total_bits
                );
                assert!(
                    same(g.target_bits, target),
                    "budget case {k}: target_bits {} vs {target}",
                    g.target_bits
                );
                ctx.mix(g.total_bits.to_bits());
                ctx.mix(u64::from(g.total_bits > g.target_bits));
            }
            (g, w) => panic!("budget case {k}: outcome {g:?} vs oracle {w:?}"),
        }
        assert_eq!(slots.len(), want.len());
        for (s, w) in slots.iter().zip(&want) {
            assert!(
                s.choice == w.choice && s.score.to_bits() == w.score.to_bits(),
                "budget case {k} tensor {:?}: ({}, {}) vs oracle ({}, {})",
                w.name,
                s.choice,
                s.score,
                w.choice,
                w.score
            );
            ctx.mix(u64::from(s.choice));
            ctx.mix(s.score.to_bits());
        }
    }
}

// ---------------------------------------------------------------------------

fn run_pass(seed: u64) -> PassResult {
    let mut rng = Rng(seed ^ 0x6767_7566_6479_6e21);
    let mut ctx = Ctx::new();
    kld_section(&mut ctx, &mut rng);
    recon_section(&mut ctx, &mut rng);
    threshold_section(&mut ctx, &mut rng);
    names_section(&mut ctx, &mut rng);
    budget_section(&mut ctx, &mut rng);
    ctx.finish()
}

fn main() {
    let seed: u64 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .expect("usage: probe SEED");

    let live_before = LIVE.load(Relaxed);
    let first = run_pass(seed);
    let live_after = LIVE.load(Relaxed);
    assert_eq!(live_after, live_before, "live heap bytes leaked by pass 1");
    let second = run_pass(seed);
    let live_end = LIVE.load(Relaxed);
    assert_eq!(live_end, live_before, "live heap bytes leaked by pass 2");
    assert_eq!(first, second, "the two passes disagree");

    println!(
        "{{\"alloc_bytes\":{},\"max_kld_err\":{:e}}}",
        first.alloc_bytes,
        f64::from_bits(first.max_err_bits)
    );
}
