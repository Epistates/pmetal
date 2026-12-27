//! Verify the nine GGUF IQ block decoders bit-for-bit against an independent
//! reference written from the ggml `dequantize_row_iq*` spec, across two
//! deterministic multi-seed passes, while counting heap allocations and
//! checking for leaked live bytes.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

#[allow(dead_code)]
#[path = "../../crates/pmetal-gguf/src/iq_grids.rs"]
mod iq_grids;

#[allow(dead_code)]
#[path = "../../crates/pmetal-gguf/src/iq_dequant.rs"]
mod iq_dequant;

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

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn fill_bytes(&mut self, dst: &mut [u8]) {
        for chunk in dst.chunks_mut(8) {
            let bytes = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
    }
}

// ---------------------------------------------------------------------------
// Independent reference (ggml-common.h / ggml-quants.c dequantize_row_iq*).
// Block cursors advance like the C pointers; multi-byte fields are assembled
// explicitly; signs use the `kmask_iq2xs` bit table.
// ---------------------------------------------------------------------------

const REF_QK_K: usize = 256;
const REF_IQ1S_DELTA: f32 = 0.125;
const REF_KMASK_IQ2XS: [u8; 8] = [1, 2, 4, 8, 16, 32, 64, 128];
const REF_KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

fn ref_ksigns() -> [u8; 128] {
    let mut t = [0u8; 128];
    for (i, slot) in t.iter_mut().enumerate() {
        let mut parity = 0u8;
        let mut v = i;
        while v != 0 {
            parity ^= (v & 1) as u8;
            v >>= 1;
        }
        *slot = i as u8 + 128 * parity;
    }
    t
}

fn ref_f16_to_f32(h: u16) -> f32 {
    let negative = h & 0x8000 != 0;
    let e = i32::from((h >> 10) & 0x1f);
    let m = u32::from(h & 0x3ff);
    let sign_bit = if negative { 1u32 << 31 } else { 0 };
    if e == 31 {
        if m == 0 {
            return f32::from_bits(sign_bit | 0x7f80_0000);
        }
        return f32::from_bits(sign_bit | 0x7fc0_0000 | (m << 13));
    }
    // Finite values are exactly representable in f32: compute (m or 1.m) * 2^k.
    let (mant, k) = if e == 0 {
        (m as f64, -24)
    } else {
        ((m | 0x400) as f64, e - 25)
    };
    let mag = (mant * 2f64.powi(k)) as f32;
    if negative { -mag } else { mag }
}

fn le16(b: &[u8], at: usize) -> u16 {
    u16::from(b[at]) | (u16::from(b[at + 1]) << 8)
}

fn le32(b: &[u8], at: usize) -> u32 {
    u32::from(le16(b, at)) | (u32::from(le16(b, at + 2)) << 16)
}

fn grid8(table_entry: u64, j: usize) -> u8 {
    (table_entry >> (8 * j)) as u8
}

fn grid4(table_entry: u32, j: usize) -> u8 {
    (table_entry >> (8 * j)) as u8
}

fn pm(mask: u8, j: usize) -> f32 {
    if mask & REF_KMASK_IQ2XS[j] != 0 {
        -1.0
    } else {
        1.0
    }
}

fn ref_iq4_nl(x: &[u8; 18], y: &mut [f32; 32]) {
    let d = ref_f16_to_f32(le16(x, 0));
    for j in 0..16 {
        let q = x[2 + j];
        y[j] = d * f32::from(REF_KVALUES_IQ4NL[(q & 0xf) as usize]);
        y[j + 16] = d * f32::from(REF_KVALUES_IQ4NL[(q >> 4) as usize]);
    }
}

fn ref_iq4_xs(x: &[u8; 136], y: &mut [f32; REF_QK_K]) {
    let d = ref_f16_to_f32(le16(x, 0));
    let scales_h = le16(x, 2);
    let mut qs = 8usize;
    let mut out = 0usize;
    for ib in 0..REF_QK_K / 32 {
        let lo = (x[4 + ib / 2] >> (4 * (ib % 2))) & 0xf;
        let hi = ((scales_h >> (2 * ib)) & 3) as u8;
        let ls = i32::from(lo | (hi << 4));
        let dl = d * (ls - 32) as f32;
        for j in 0..16 {
            y[out + j] = dl * f32::from(REF_KVALUES_IQ4NL[(x[qs + j] & 0xf) as usize]);
            y[out + j + 16] = dl * f32::from(REF_KVALUES_IQ4NL[(x[qs + j] >> 4) as usize]);
        }
        out += 32;
        qs += 16;
    }
}

fn ref_iq2_xxs(x: &[u8; 66], y: &mut [f32; REF_QK_K], ksigns: &[u8; 128]) {
    let d = ref_f16_to_f32(le16(x, 0));
    let mut out = 0usize;
    for ib32 in 0..REF_QK_K / 32 {
        let base = 2 + 8 * ib32;
        let aux1 = le32(x, base + 4);
        let db = d * (0.5f32 + (aux1 >> 28) as f32) * 0.25f32;
        for l in 0..4 {
            let g = iq_grids::IQ2XXS_GRID[x[base + l] as usize];
            let s = ksigns[((aux1 >> (7 * l)) & 127) as usize];
            for j in 0..8 {
                y[out + j] = db * f32::from(grid8(g, j)) * pm(s, j);
            }
            out += 8;
        }
    }
}

fn ref_iq2_xs(x: &[u8; 74], y: &mut [f32; REF_QK_K], ksigns: &[u8; 128]) {
    let d = ref_f16_to_f32(le16(x, 0));
    let mut out = 0usize;
    for ib32 in 0..REF_QK_K / 32 {
        let sc = x[66 + ib32];
        let db = [
            d * (0.5f32 + f32::from(sc & 0xf)) * 0.25f32,
            d * (0.5f32 + f32::from(sc >> 4)) * 0.25f32,
        ];
        for l in 0..4 {
            let q = le16(x, 2 + 2 * (4 * ib32 + l));
            let g = iq_grids::IQ2XS_GRID[(q & 511) as usize];
            let s = ksigns[(q >> 9) as usize];
            for j in 0..8 {
                y[out + j] = db[l / 2] * f32::from(grid8(g, j)) * pm(s, j);
            }
            out += 8;
        }
    }
}

fn ref_iq2_s(x: &[u8; 82], y: &mut [f32; REF_QK_K]) {
    let d = ref_f16_to_f32(le16(x, 0));
    let mut qs = 2usize;
    let mut signs = 2 + REF_QK_K / 8;
    let mut out = 0usize;
    for ib32 in 0..REF_QK_K / 32 {
        let sc = x[74 + ib32];
        let qh = usize::from(x[66 + ib32]);
        let db = [
            d * (0.5f32 + f32::from(sc & 0xf)) * 0.25f32,
            d * (0.5f32 + f32::from(sc >> 4)) * 0.25f32,
        ];
        for l in 0..4 {
            let dl = db[l / 2];
            let g = iq_grids::IQ2S_GRID[usize::from(x[qs + l]) | ((qh << (8 - 2 * l)) & 0x300)];
            for j in 0..8 {
                y[out + j] = dl * f32::from(grid8(g, j)) * pm(x[signs + l], j);
            }
            out += 8;
        }
        qs += 4;
        signs += 4;
    }
}

fn ref_iq3_xxs(x: &[u8; 98], y: &mut [f32; REF_QK_K], ksigns: &[u8; 128]) {
    let d = ref_f16_to_f32(le16(x, 0));
    let mut qs = 2usize;
    let scales_and_signs = 2 + REF_QK_K / 4;
    let mut out = 0usize;
    for ib32 in 0..REF_QK_K / 32 {
        let aux32 = le32(x, scales_and_signs + 4 * ib32);
        let db = d * (0.5f32 + (aux32 >> 28) as f32) * 0.5f32;
        for l in 0..4 {
            let s = ksigns[((aux32 >> (7 * l)) & 127) as usize];
            let g1 = iq_grids::IQ3XXS_GRID[x[qs + 2 * l] as usize];
            let g2 = iq_grids::IQ3XXS_GRID[x[qs + 2 * l + 1] as usize];
            for j in 0..4 {
                y[out + j] = db * f32::from(grid4(g1, j)) * pm(s, j);
                y[out + j + 4] = db * f32::from(grid4(g2, j)) * pm(s, j + 4);
            }
            out += 8;
        }
        qs += 8;
    }
}

fn ref_iq3_s(x: &[u8; 110], y: &mut [f32; REF_QK_K]) {
    let d = ref_f16_to_f32(le16(x, 0));
    let mut qs = 2usize;
    let mut qh = 66usize;
    let mut signs = 74usize;
    let mut out = 0usize;
    let mut ib32 = 0usize;
    while ib32 < REF_QK_K / 32 {
        let sc = x[106 + ib32 / 2];
        let db1 = d * (1 + 2 * i32::from(sc & 0xf)) as f32;
        let db2 = d * (1 + 2 * i32::from(sc >> 4)) as f32;
        for (db, h) in [(db1, x[qh]), (db2, x[qh + 1])] {
            let h = usize::from(h);
            for l in 0..4 {
                let g1 =
                    iq_grids::IQ3S_GRID[usize::from(x[qs + 2 * l]) | ((h << (8 - 2 * l)) & 256)];
                let g2 = iq_grids::IQ3S_GRID
                    [usize::from(x[qs + 2 * l + 1]) | ((h << (7 - 2 * l)) & 256)];
                for j in 0..4 {
                    y[out + j] = db * f32::from(grid4(g1, j)) * pm(x[signs + l], j);
                    y[out + j + 4] = db * f32::from(grid4(g2, j)) * pm(x[signs + l], j + 4);
                }
                out += 8;
            }
            qs += 8;
            signs += 4;
        }
        qh += 2;
        ib32 += 2;
    }
}

fn ref_iq1_s(x: &[u8; 50], y: &mut [f32; REF_QK_K]) {
    let d = ref_f16_to_f32(le16(x, 0));
    let mut qs = 2usize;
    let mut out = 0usize;
    for ib in 0..REF_QK_K / 32 {
        let qh = le16(x, 34 + 2 * ib);
        let dl = d * (2 * i32::from((qh >> 12) & 7) + 1) as f32;
        let delta = if qh & 0x8000 != 0 {
            -REF_IQ1S_DELTA
        } else {
            REF_IQ1S_DELTA
        };
        for l in 0..4 {
            let g = iq_grids::IQ1S_GRID
                [usize::from(x[qs + l]) | (usize::from((qh >> (3 * l)) & 7) << 8)];
            for j in 0..8 {
                y[out + j] = dl * (f32::from(grid8(g, j) as i8) + delta);
            }
            out += 8;
        }
        qs += 4;
    }
}

fn ref_iq1_m(x: &[u8; 56], y: &mut [f32; REF_QK_K]) {
    let sc = [le16(x, 48), le16(x, 50), le16(x, 52), le16(x, 54)];
    let scale_u16 =
        (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    let d = ref_f16_to_f32(scale_u16);
    let mut qs = 0usize;
    let mut qh = 32usize;
    let mut out = 0usize;
    for ib in 0..REF_QK_K / 32 {
        let dl1 = d * (2 * i32::from((sc[ib / 2] >> (6 * (ib % 2))) & 0x7) + 1) as f32;
        let dl2 = d * (2 * i32::from((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1) as f32;
        let h0 = u16::from(x[qh]);
        let h1 = u16::from(x[qh + 1]);
        let idx = [
            u16::from(x[qs]) | ((h0 << 8) & 0x700),
            u16::from(x[qs + 1]) | ((h0 << 4) & 0x700),
            u16::from(x[qs + 2]) | ((h1 << 8) & 0x700),
            u16::from(x[qs + 3]) | ((h1 << 4) & 0x700),
        ];
        let delta = [
            if h0 & 0x08 != 0 {
                -REF_IQ1S_DELTA
            } else {
                REF_IQ1S_DELTA
            },
            if h0 & 0x80 != 0 {
                -REF_IQ1S_DELTA
            } else {
                REF_IQ1S_DELTA
            },
            if h1 & 0x08 != 0 {
                -REF_IQ1S_DELTA
            } else {
                REF_IQ1S_DELTA
            },
            if h1 & 0x80 != 0 {
                -REF_IQ1S_DELTA
            } else {
                REF_IQ1S_DELTA
            },
        ];
        for l in 0..4 {
            let dl = if l < 2 { dl1 } else { dl2 };
            let g = iq_grids::IQ1S_GRID[idx[l] as usize];
            for j in 0..8 {
                y[out + j] = dl * (f32::from(grid8(g, j) as i8) + delta[l]);
            }
            out += 8;
        }
        qs += 4;
        qh += 2;
    }
}

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

const EDGE_F16: [u16; 16] = [
    0x0000, // +0
    0x8000, // -0
    0x0001, // smallest positive subnormal
    0x83ff, // largest negative subnormal
    0x0400, // smallest normal
    0x7bff, // max finite
    0xfbff, // min finite
    0x7c00, // +inf
    0xfc00, // -inf
    0x7e00, // quiet NaN
    0x7d55, // signalling NaN with payload
    0x3c00, // 1.0
    0xbc00, // -1.0
    0x3555, // ~0.333
    0x2e66, // ~0.1
    0xc4d2, // ~-4.8
];

fn assert_bits_eq(name: &str, case: usize, got: &[f32], exp: &[f32]) {
    for (i, (g, e)) in got.iter().zip(exp).enumerate() {
        assert_eq!(
            g.to_bits(),
            e.to_bits(),
            "{name} mismatch case={case} i={i}: got {:#010x}, expected {:#010x}",
            g.to_bits(),
            e.to_bits()
        );
    }
}

/// Fill `block` for regime `case`: zero, all-0xff, edge f16 scale on random
/// payload, or fully random with a finite random scale.
fn fill_block(rng: &mut SplitMix64, block: &mut [u8], case: usize) -> Option<u16> {
    match case {
        0 => {
            block.fill(0);
            None
        }
        1 => {
            block.fill(0xff);
            None
        }
        2 => {
            block.fill(0x55);
            None
        }
        3 => {
            block.fill(0xaa);
            None
        }
        _ => {
            rng.fill_bytes(block);
            let k = case - 4;
            if k < EDGE_F16.len() {
                Some(EDGE_F16[k])
            } else if k % 5 == 0 {
                // Fully random scale bits (including inf/NaN/subnormal).
                None
            } else {
                Some((rng.next_u64() as u16) & 0xfbff)
            }
        }
    }
}

fn set_leading_f16(block: &mut [u8], d: Option<u16>) {
    if let Some(d) = d {
        block[0..2].copy_from_slice(&d.to_le_bytes());
    }
}

fn set_iq1m_scale(block: &mut [u8; 56], d: Option<u16>) {
    if let Some(d) = d {
        for w in 0..4 {
            let at = 48 + 2 * w;
            let word = le16(block, at);
            let nib = (d >> (4 * w)) & 0xf;
            let word = (word & 0x0fff) | (nib << 12);
            block[at..at + 2].copy_from_slice(&word.to_le_bytes());
        }
    }
}

const CASES: usize = 72;
const SENTINEL: u32 = 0x7fc0_00aa;

#[inline(never)]
fn run_pass(seed: u64, ksigns: &[u8; 128]) {
    let mut rng = SplitMix64(seed);
    let mut got = [0.0f32; REF_QK_K];
    let mut exp = [0.0f32; REF_QK_K];

    for case in 0..CASES {
        // IQ4_NL
        let mut b = [0u8; 18];
        let d = fill_block(&mut rng, &mut b, case);
        set_leading_f16(&mut b, d);
        let mut g32 = [f32::from_bits(SENTINEL); 32];
        let mut e32 = [f32::from_bits(SENTINEL); 32];
        iq_dequant::dequantize_block_iq4_nl(black_box(&b), black_box(&mut g32));
        ref_iq4_nl(&b, &mut e32);
        assert_bits_eq("iq4_nl", case, &g32, &e32);

        macro_rules! check256 {
            ($name:literal, $n:literal, $dut:path, $reference:expr, $scale:ident) => {{
                let mut b = [0u8; $n];
                let d = fill_block(&mut rng, &mut b, case);
                $scale(&mut b, d);
                got.fill(f32::from_bits(SENTINEL));
                exp.fill(f32::from_bits(SENTINEL));
                $dut(black_box(&b), black_box(&mut got));
                $reference(&b, &mut exp);
                assert_bits_eq($name, case, &got, &exp);
            }};
        }

        fn lead<const N: usize>(b: &mut [u8; N], d: Option<u16>) {
            set_leading_f16(b, d);
        }

        check256!(
            "iq4_xs",
            136,
            iq_dequant::dequantize_block_iq4_xs,
            ref_iq4_xs,
            lead
        );
        check256!(
            "iq2_xxs",
            66,
            iq_dequant::dequantize_block_iq2_xxs,
            |b: &[u8; 66], y: &mut [f32; REF_QK_K]| ref_iq2_xxs(b, y, ksigns),
            lead
        );
        check256!(
            "iq2_xs",
            74,
            iq_dequant::dequantize_block_iq2_xs,
            |b: &[u8; 74], y: &mut [f32; REF_QK_K]| ref_iq2_xs(b, y, ksigns),
            lead
        );
        check256!(
            "iq2_s",
            82,
            iq_dequant::dequantize_block_iq2_s,
            ref_iq2_s,
            lead
        );
        check256!(
            "iq3_xxs",
            98,
            iq_dequant::dequantize_block_iq3_xxs,
            |b: &[u8; 98], y: &mut [f32; REF_QK_K]| ref_iq3_xxs(b, y, ksigns),
            lead
        );
        check256!(
            "iq3_s",
            110,
            iq_dequant::dequantize_block_iq3_s,
            ref_iq3_s,
            lead
        );
        check256!(
            "iq1_s",
            50,
            iq_dequant::dequantize_block_iq1_s,
            ref_iq1_s,
            lead
        );
        check256!(
            "iq1_m",
            56,
            iq_dequant::dequantize_block_iq1_m,
            ref_iq1_m,
            set_iq1m_scale
        );
    }

    // Exhaustive f16 scale sweep through IQ4_NL (every nibble in both halves)
    // and IQ1_M (scale split over four nibbles), covering the full f16 decode.
    let mut b = [0u8; 18];
    for j in 0..16 {
        b[2 + j] = (j as u8) | (((15 - j) as u8) << 4);
    }
    let mut m = [0u8; 56];
    rng.fill_bytes(&mut m);
    for bits in 0..=u16::MAX {
        b[0..2].copy_from_slice(&bits.to_le_bytes());
        let mut g32 = [f32::from_bits(SENTINEL); 32];
        let mut e32 = [f32::from_bits(SENTINEL); 32];
        iq_dequant::dequantize_block_iq4_nl(black_box(&b), black_box(&mut g32));
        ref_iq4_nl(&b, &mut e32);
        assert_bits_eq("iq4_nl f16 sweep", usize::from(bits), &g32, &e32);

        if bits % 61 == 0 || bits & 0x7c00 == 0x7c00 || bits & 0x7c00 == 0 {
            set_iq1m_scale(&mut m, Some(bits));
            iq_dequant::dequantize_block_iq1_m(black_box(&m), black_box(&mut got));
            ref_iq1_m(&m, &mut exp);
            assert_bits_eq("iq1_m f16 sweep", usize::from(bits), &got, &exp);
        }
    }
}

fn main() {
    let ksigns = ref_ksigns();

    // Shared tables are part of the module's contract (re-exported by iq_quants).
    assert_eq!(iq_dequant::KSIGNS_IQ2XS, ksigns, "KSIGNS_IQ2XS mismatch");
    assert_eq!(
        &ksigns[..16],
        &[
            0, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15
        ]
    );
    assert_eq!(
        iq_dequant::KVALUES_IQ4NL,
        REF_KVALUES_IQ4NL,
        "KVALUES_IQ4NL mismatch"
    );
    assert_eq!(iq_dequant::IQ1S_DELTA.to_bits(), REF_IQ1S_DELTA.to_bits());

    // Sanity-check the reference f16 decoder on known values.
    assert_eq!(ref_f16_to_f32(0x3c00).to_bits(), 1.0f32.to_bits());
    assert_eq!(ref_f16_to_f32(0x0001).to_bits(), 2f32.powi(-24).to_bits());
    assert_eq!(ref_f16_to_f32(0x7bff).to_bits(), 65504.0f32.to_bits());
    assert_eq!(ref_f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());

    let mut alloc_bytes = 0usize;
    // Two consecutive independent passes, each over several seeds.
    for seeds in [
        [
            0x1234_5678_9abc_def0u64,
            0x0f1e_2d3c_4b5a_6978,
            0xdead_beef_cafe_f00d,
        ],
        [
            0xa5a5_5a5a_1234_5678u64,
            0x0123_4567_89ab_cdef,
            0x9e37_79b9_7f4a_7c15,
        ],
    ] {
        let live_before = LIVE.load(Relaxed);
        let before = BYTES.load(Relaxed);
        for seed in seeds {
            run_pass(black_box(seed), &ksigns);
        }
        alloc_bytes += BYTES.load(Relaxed) - before;
        let live_after = LIVE.load(Relaxed);
        assert_eq!(
            live_after, live_before,
            "live heap bytes leaked: before={live_before}, after={live_after}"
        );
    }

    println!("{alloc_bytes}");
}
