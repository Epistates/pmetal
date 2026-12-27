//! Verify GGUF K-quant block decoders bit-exactness and zero heap allocation
//! against an independent reference oracle across two deterministic passes.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal-gguf/src/k_quant_dequant.rs"]
mod k_quant_dequant;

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

    fn fill_bytes(&mut self, dst: &mut [u8]) {
        for chunk in dst.chunks_mut(8) {
            let bytes = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
    }
}

const REF_QK_K: usize = 256;
const REF_K_SCALE_SIZE: usize = 12;

fn ref_f16_to_f32(bits: u16) -> f32 {
    if bits & 0x7fff == 0 {
        return f32::from_bits(u32::from(bits) << 16);
    }
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from(bits & 0x7c00);
    let man = u32::from(bits & 0x03ff);
    if exp == 0x7c00 {
        if man == 0 {
            return f32::from_bits(sign | 0x7f80_0000);
        }
        return f32::from_bits(sign | 0x7fc0_0000 | (man << 13));
    }
    if exp == 0 {
        let mut m = man;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        let f32_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (m << 13));
    }
    let f32_exp = ((((exp >> 10) as i32) - 15 + 127) as u32) << 23;
    f32::from_bits(sign | f32_exp | (man << 13))
}

fn ref_read_f16(bytes: &[u8], at: usize) -> f32 {
    ref_f16_to_f32(u16::from_le_bytes([bytes[at], bytes[at + 1]]))
}

fn ref_get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

fn ref_dequantize_q2_k(block: &[u8; 84], y: &mut [f32; REF_QK_K]) {
    let scales = &block[..16];
    let qs = &block[16..80];
    let d = ref_read_f16(block, 80);
    let min = ref_read_f16(block, 82);
    let mut is = 0usize;
    let mut y_idx = 0usize;
    for half in 0..2 {
        let q = &qs[32 * half..32 * half + 32];
        let mut shift = 0;
        for _ in 0..4 {
            let sc = scales[is];
            is += 1;
            let dl = d * f32::from(sc & 0x0f);
            let ml = min * f32::from(sc >> 4);
            for l in 0..16 {
                y[y_idx] = dl * f32::from((q[l] >> shift) & 3) - ml;
                y_idx += 1;
            }
            let sc = scales[is];
            is += 1;
            let dl = d * f32::from(sc & 0x0f);
            let ml = min * f32::from(sc >> 4);
            for l in 0..16 {
                y[y_idx] = dl * f32::from((q[16 + l] >> shift) & 3) - ml;
                y_idx += 1;
            }
            shift += 2;
        }
    }
}

fn ref_dequantize_q3_k(block: &[u8; 110], y: &mut [f32; REF_QK_K]) {
    let hmask = &block[..32];
    let qs = &block[32..96];
    let d_all = ref_read_f16(block, 108);
    let mut scales = [0i32; 16];
    for j in 0..16 {
        let low = if j < 8 {
            block[96 + j] & 0x0f
        } else {
            block[96 + j - 8] >> 4
        };
        let high = (block[104 + (j % 4)] >> (2 * (j / 4))) & 3;
        scales[j] = i32::from(low | (high << 4)) - 32;
    }

    let mut is = 0usize;
    let mut m = 1u8;
    let mut y_idx = 0usize;
    for half in 0..2 {
        let q = &qs[32 * half..32 * half + 32];
        let mut shift = 0;
        for _ in 0..4 {
            let dl = d_all * scales[is] as f32;
            is += 1;
            for l in 0..16 {
                let low = i32::from((q[l] >> shift) & 3);
                let high = if hmask[l] & m != 0 { 0 } else { 4 };
                y[y_idx] = dl * (low - high) as f32;
                y_idx += 1;
            }
            let dl = d_all * scales[is] as f32;
            is += 1;
            for l in 0..16 {
                let idx = 16 + l;
                let low = i32::from((q[idx] >> shift) & 3);
                let high = if hmask[idx] & m != 0 { 0 } else { 4 };
                y[y_idx] = dl * (low - high) as f32;
                y_idx += 1;
            }
            shift += 2;
            m <<= 1;
        }
    }
}

fn ref_dequantize_q4_k(block: &[u8; 144], y: &mut [f32; REF_QK_K]) {
    let d = ref_read_f16(block, 0);
    let min = ref_read_f16(block, 2);
    let scales = &block[4..16];
    let qs = &block[16..144];
    let mut is = 0usize;
    for j in 0..4 {
        let q = &qs[32 * j..32 * j + 32];
        let (sc1, m1) = ref_get_scale_min_k4(is, scales);
        let (sc2, m2) = ref_get_scale_min_k4(is + 1, scales);
        is += 2;
        let (d1, m1) = (d * f32::from(sc1), min * f32::from(m1));
        let (d2, m2) = (d * f32::from(sc2), min * f32::from(m2));
        for l in 0..32 {
            y[64 * j + l] = d1 * f32::from(q[l] & 0x0f) - m1;
        }
        for l in 0..32 {
            y[64 * j + 32 + l] = d2 * f32::from(q[l] >> 4) - m2;
        }
    }
}

fn ref_dequantize_q5_k(block: &[u8; 176], y: &mut [f32; REF_QK_K]) {
    let d = ref_read_f16(block, 0);
    let min = ref_read_f16(block, 2);
    let scales = &block[4..16];
    let qh = &block[16..48];
    let qs = &block[48..176];
    let mut is = 0usize;
    let (mut u1, mut u2) = (1u8, 2u8);
    for j in 0..4 {
        let q = &qs[32 * j..32 * j + 32];
        let (sc1, m1) = ref_get_scale_min_k4(is, scales);
        let (sc2, m2) = ref_get_scale_min_k4(is + 1, scales);
        is += 2;
        let (d1, m1) = (d * f32::from(sc1), min * f32::from(m1));
        let (d2, m2) = (d * f32::from(sc2), min * f32::from(m2));
        for l in 0..32 {
            let h1 = if qh[l] & u1 != 0 { 16 } else { 0 };
            y[64 * j + l] = d1 * f32::from((q[l] & 0x0f) + h1) - m1;
        }
        for l in 0..32 {
            let h2 = if qh[l] & u2 != 0 { 16 } else { 0 };
            y[64 * j + 32 + l] = d2 * f32::from((q[l] >> 4) + h2) - m2;
        }
        u1 <<= 2;
        u2 <<= 2;
    }
}

fn ref_dequantize_q6_k(block: &[u8; 210], y: &mut [f32; REF_QK_K]) {
    let d = ref_read_f16(block, 208);
    for half in 0..2 {
        let ql = &block[64 * half..64 * half + 64];
        let qh = &block[128 + 32 * half..128 + 32 * half + 32];
        let sc = &block[192 + 8 * half..192 + 8 * half + 8];
        let base = 128 * half;
        for l in 0..32 {
            let is = l / 16;
            let q1 = i32::from((ql[l] & 0x0f) | ((qh[l] & 3) << 4)) - 32;
            let q2 = i32::from((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) - 32;
            let q3 = i32::from((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            let q4 = i32::from((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[base + l] = d * f32::from(sc[is] as i8) * q1 as f32;
            y[base + l + 32] = d * f32::from(sc[is + 2] as i8) * q2 as f32;
            y[base + l + 64] = d * f32::from(sc[is + 4] as i8) * q3 as f32;
            y[base + l + 96] = d * f32::from(sc[is + 6] as i8) * q4 as f32;
        }
    }
}

fn ref_dequantize_q8_k(block: &[u8; 292], y: &mut [f32; REF_QK_K]) {
    let d = f32::from_le_bytes([block[0], block[1], block[2], block[3]]);
    for l in 0..REF_QK_K {
        y[l] = d * f32::from(block[4 + l] as i8);
    }
}

fn assert_blocks_eq(label: &str, block_idx: usize, got: &[f32; REF_QK_K], exp: &[f32; REF_QK_K]) {
    for i in 0..REF_QK_K {
        let gb = got[i].to_bits();
        let eb = exp[i].to_bits();
        assert_eq!(
            gb, eb,
            "{label} block {block_idx} elem {i}: got {:#010x} ({}), expected {:#010x} ({})",
            gb, got[i], eb, exp[i]
        );
    }
}

fn pick_edge_f16(idx: usize) -> u16 {
    match idx {
        0 => 0x0000, // +0.0
        1 => 0x8000, // -0.0
        2 => 0x0001, // smallest positive subnormal
        3 => 0x8001, // smallest negative subnormal
        4 => 0x03ff, // largest positive subnormal
        5 => 0x0400, // smallest positive normal
        6 => 0x3c00, // +1.0
        7 => 0xbc00, // -1.0
        8 => 0x7bff, // max finite f16
        9 => 0xfbff, // min finite f16
        10 => 0x7c00, // +Inf
        11 => 0xfc00, // -Inf
        12 => 0x7e00, // quiet NaN
        13 => 0x7c01, // signaling NaN
        _ => 0x3555, // ~0.333
    }
}

fn pick_edge_f32(idx: usize) -> f32 {
    match idx {
        0 => 0.0,
        1 => -0.0,
        2 => f32::from_bits(0x0000_0001), // smallest subnormal
        3 => f32::from_bits(0x807f_ffff), // largest negative subnormal
        4 => 1.0 / 127.0,
        5 => -0.25,
        6 => 1.0,
        7 => f32::INFINITY,
        8 => f32::NEG_INFINITY,
        9 => f32::NAN,
        10 => f32::from_bits(0x7fc0_1234),
        _ => 0.03125,
    }
}

#[inline(never)]
fn run_pass(seed: u64) {
    let mut rng = SplitMix64(seed);
    let before = BYTES.load(Relaxed);

    assert_eq!(black_box(k_quant_dequant::QK_K), REF_QK_K);
    assert_eq!(black_box(k_quant_dequant::K_SCALE_SIZE), REF_K_SCALE_SIZE);

    // Exhaustive f16 -> f32 check across all 65,536 bit patterns.
    for bits in 0..=u16::MAX {
        let got = k_quant_dequant::f16_to_f32(black_box(bits));
        let exp = ref_f16_to_f32(bits);
        assert_eq!(
            got.to_bits(),
            exp.to_bits(),
            "f16_to_f32 mismatch at {bits:#06x}: got {:#010x}, expected {:#010x}",
            got.to_bits(),
            exp.to_bits()
        );
    }

    // Thorough get_scale_min_k4 check across edge and random 12-byte arrays.
    for case in 0..64usize {
        let mut q = [0u8; REF_K_SCALE_SIZE];
        match case {
            0 => q.fill(0),
            1 => q.fill(0xff),
            2 => q.fill(0xaa),
            3 => q.fill(0x55),
            _ => rng.fill_bytes(&mut q),
        }
        for j in 0..8 {
            let got = k_quant_dequant::get_scale_min_k4(black_box(j), black_box(&q));
            let exp = ref_get_scale_min_k4(j, &q);
            assert_eq!(got, exp, "get_scale_min_k4 mismatch case={case} j={j}");
        }
    }

    let mut got = [0.0f32; REF_QK_K];
    let mut exp = [0.0f32; REF_QK_K];

    for b in 0..24usize {
        // Q2_K
        let mut q2 = [0u8; 84];
        match b {
            0 => q2.fill(0),
            1 => q2.fill(0xff),
            _ => {
                rng.fill_bytes(&mut q2);
                if b < 16 {
                    let d = pick_edge_f16(b).to_le_bytes();
                    let dm = pick_edge_f16(b + 1).to_le_bytes();
                    q2[80..82].copy_from_slice(&d);
                    q2[82..84].copy_from_slice(&dm);
                } else {
                    // Keep super-block factors finite across random stress blocks.
                    let d = ((rng.next_u32() as u16) & 0x7bff).to_le_bytes();
                    let dm = ((rng.next_u32() as u16) & 0xfbff).to_le_bytes();
                    q2[80..82].copy_from_slice(&d);
                    q2[82..84].copy_from_slice(&dm);
                }
            }
        }
        got.fill(f32::from_bits(0x7fc0_00aa));
        exp.fill(f32::from_bits(0x7fc0_00aa));
        k_quant_dequant::dequantize_block_q2_k(black_box(&q2), black_box(&mut got));
        ref_dequantize_q2_k(&q2, &mut exp);
        assert_blocks_eq("q2_k", b, &got, &exp);

        // Q3_K
        let mut q3 = [0u8; 110];
        match b {
            0 => q3.fill(0),
            1 => q3.fill(0xff),
            _ => {
                rng.fill_bytes(&mut q3);
                let d = if b < 16 {
                    pick_edge_f16(b)
                } else {
                    (rng.next_u32() as u16) & 0xfbff
                };
                q3[108..110].copy_from_slice(&d.to_le_bytes());
            }
        }
        got.fill(f32::from_bits(0x7fc0_00aa));
        exp.fill(f32::from_bits(0x7fc0_00aa));
        k_quant_dequant::dequantize_block_q3_k(black_box(&q3), black_box(&mut got));
        ref_dequantize_q3_k(&q3, &mut exp);
        assert_blocks_eq("q3_k", b, &got, &exp);

        // Q4_K
        let mut q4 = [0u8; 144];
        match b {
            0 => q4.fill(0),
            1 => q4.fill(0xff),
            _ => {
                rng.fill_bytes(&mut q4);
                let (d, dm) = if b < 16 {
                    (pick_edge_f16(b), pick_edge_f16((b + 3) % 15))
                } else {
                    (
                        (rng.next_u32() as u16) & 0xfbff,
                        (rng.next_u32() as u16) & 0x7bff,
                    )
                };
                q4[0..2].copy_from_slice(&d.to_le_bytes());
                q4[2..4].copy_from_slice(&dm.to_le_bytes());
            }
        }
        got.fill(f32::from_bits(0x7fc0_00aa));
        exp.fill(f32::from_bits(0x7fc0_00aa));
        k_quant_dequant::dequantize_block_q4_k(black_box(&q4), black_box(&mut got));
        ref_dequantize_q4_k(&q4, &mut exp);
        assert_blocks_eq("q4_k", b, &got, &exp);

        // Q5_K
        let mut q5 = [0u8; 176];
        match b {
            0 => q5.fill(0),
            1 => q5.fill(0xff),
            _ => {
                rng.fill_bytes(&mut q5);
                let (d, dm) = if b < 16 {
                    (pick_edge_f16((b + 2) % 15), pick_edge_f16((b + 5) % 15))
                } else {
                    (
                        (rng.next_u32() as u16) & 0x7bff,
                        (rng.next_u32() as u16) & 0xfbff,
                    )
                };
                q5[0..2].copy_from_slice(&d.to_le_bytes());
                q5[2..4].copy_from_slice(&dm.to_le_bytes());
            }
        }
        got.fill(f32::from_bits(0x7fc0_00aa));
        exp.fill(f32::from_bits(0x7fc0_00aa));
        k_quant_dequant::dequantize_block_q5_k(black_box(&q5), black_box(&mut got));
        ref_dequantize_q5_k(&q5, &mut exp);
        assert_blocks_eq("q5_k", b, &got, &exp);

        // Q6_K
        let mut q6 = [0u8; 210];
        match b {
            0 => q6.fill(0),
            1 => q6.fill(0xff),
            _ => {
                rng.fill_bytes(&mut q6);
                let d = if b < 16 {
                    pick_edge_f16((b + 1) % 15)
                } else {
                    (rng.next_u32() as u16) & 0xfbff
                };
                q6[208..210].copy_from_slice(&d.to_le_bytes());
            }
        }
        got.fill(f32::from_bits(0x7fc0_00aa));
        exp.fill(f32::from_bits(0x7fc0_00aa));
        k_quant_dequant::dequantize_block_q6_k(black_box(&q6), black_box(&mut got));
        ref_dequantize_q6_k(&q6, &mut exp);
        assert_blocks_eq("q6_k", b, &got, &exp);

        // Q8_K
        let mut q8 = [0u8; 292];
        match b {
            0 => q8.fill(0),
            1 => q8.fill(0xff),
            _ => {
                rng.fill_bytes(&mut q8);
                let d = if b < 12 {
                    pick_edge_f32(b)
                } else {
                    let s = ((rng.next_u32() as i32) >> 8) as f32 / (1u32 << 16) as f32;
                    s
                };
                q8[0..4].copy_from_slice(&d.to_le_bytes());
            }
        }
        got.fill(f32::from_bits(0x7fc0_00aa));
        exp.fill(f32::from_bits(0x7fc0_00aa));
        k_quant_dequant::dequantize_block_q8_k(black_box(&q8), black_box(&mut got));
        ref_dequantize_q8_k(&q8, &mut exp);
        assert_blocks_eq("q8_k", b, &got, &exp);
    }

    let delta = BYTES.load(Relaxed) - before;
    assert_eq!(
        delta, 0,
        "k_quant_dequant must perform zero heap allocations, got {delta}"
    );
}

fn main() {
    run_pass(0x6a09_e667_f3bc_c908);
    run_pass(0xbb67_ae85_84ca_a73b);
}
