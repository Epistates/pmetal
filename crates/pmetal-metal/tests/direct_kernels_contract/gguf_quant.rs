use super::*;

#[repr(C, align(16384))]
struct AlignedPage([u8; 16_384]);

fn host_e8m0_to_f64(x: u8) -> f64 {
    let bits = if x == 0 {
        0x0040_0000u32
    } else {
        (x as u32) << 23
    };
    f32::from_bits(bits) as f64
}

fn host_ue4m3_to_f64(x: u8) -> f64 {
    if x == 0x7F {
        return 0.0;
    }
    let e = ((x >> 3) & 0xF) as u32;
    let m = (x & 0x7) as u32;
    if e == 0 {
        (m as f64) * (1.0 / 512.0)
    } else {
        f32::from_bits(((e + 120) << 23) | (m << 20)) as f64
    }
}

fn host_half_at(b: &[u8], off: usize) -> f64 {
    f16::from_bits(u16::from_le_bytes([b[off], b[off + 1]])).to_f64()
}

fn host_scale_min_k4(j: usize, k: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j + k] & 63, q[j + 4 + k] & 63)
    } else {
        (
            (q[j + 4 + k] & 0x0F) | ((q[j - 4 + k] & 0xC0) >> 2),
            (q[j + 4 + k] >> 4) | ((q[j + k] & 0xC0) >> 2),
        )
    }
}

fn parse_gguf_table(name: &str) -> Vec<u64> {
    let src = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/kernels/metal/gguf_tables.h"
    ))
    .expect("read gguf_tables.h");
    let marker = format!(" {name},");
    let mut vals = Vec::new();
    let mut in_table = false;
    for line in src.lines() {
        if line.contains(&marker) && line.contains("GGML_TABLE_BEGIN") {
            in_table = true;
            continue;
        }
        if in_table {
            if line.contains("GGML_TABLE_END") {
                break;
            }
            for tok in line.split(',') {
                let t = tok.trim();
                if t.is_empty() {
                    continue;
                }
                let v = if let Some(hex) = t.strip_prefix("0x") {
                    u64::from_str_radix(hex, 16).expect("hex table entry")
                } else {
                    t.parse::<u64>().expect("dec table entry")
                };
                vals.push(v);
            }
        }
    }
    assert!(!vals.is_empty(), "parsed empty table for {name}");
    vals
}

struct GgufHostTables {
    kmask: Vec<u64>,
    ksigns: Vec<u64>,
    iq2xxs: Vec<u64>,
    iq2xs: Vec<u64>,
    iq2s: Vec<u64>,
    iq3xxs: Vec<u64>,
    iq3s: Vec<u64>,
    iq1s: Vec<u64>,
}

impl GgufHostTables {
    fn load() -> Self {
        Self {
            kmask: parse_gguf_table("kmask_iq2xs"),
            ksigns: parse_gguf_table("ksigns_iq2xs"),
            iq2xxs: parse_gguf_table("iq2xxs_grid"),
            iq2xs: parse_gguf_table("iq2xs_grid"),
            iq2s: parse_gguf_table("iq2s_grid"),
            iq3xxs: parse_gguf_table("iq3xxs_grid"),
            iq3s: parse_gguf_table("iq3s_grid"),
            iq1s: parse_gguf_table("iq1s_grid_gpu"),
        }
    }
}

fn host_dequant_gguf_elem(qt: GgufQuantType, blk: &[u8], idx: usize, tbl: &GgufHostTables) -> f64 {
    const IQ4NL: [f64; 16] = [
        -127., -104., -83., -65., -49., -35., -22., -10., 1., 13., 25., 38., 53., 69., 89., 113.,
    ];
    const MXFP4: [f64; 16] = [
        0., 0.5, 1., 1.5, 2., 3., 4., 6., -0., -0.5, -1., -1.5, -2., -3., -4., -6.,
    ];
    match qt {
        GgufQuantType::Q4_0 => {
            let d = host_half_at(blk, 0);
            let b = blk[2 + (idx & 15)];
            let q = if idx < 16 { b & 0x0F } else { b >> 4 };
            d * (q as f64 - 8.0)
        }
        GgufQuantType::Q4_1 => {
            let d = host_half_at(blk, 0);
            let m = host_half_at(blk, 2);
            let b = blk[4 + (idx & 15)];
            let q = if idx < 16 { b & 0x0F } else { b >> 4 };
            d * (q as f64) + m
        }
        GgufQuantType::Q5_0 => {
            let d = host_half_at(blk, 0);
            let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
            let b = blk[6 + (idx & 15)];
            let lo = if idx < 16 { b & 0x0F } else { b >> 4 } as u32;
            let hi = ((qh >> idx) & 1) << 4;
            d * ((lo | hi) as f64 - 16.0)
        }
        GgufQuantType::Q5_1 => {
            let d = host_half_at(blk, 0);
            let m = host_half_at(blk, 2);
            let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
            let b = blk[8 + (idx & 15)];
            let lo = if idx < 16 { b & 0x0F } else { b >> 4 } as u32;
            let hi = ((qh >> idx) & 1) << 4;
            d * ((lo | hi) as f64) + m
        }
        GgufQuantType::Q8_0 => host_half_at(blk, 0) * ((blk[2 + idx] as i8) as f64),
        GgufQuantType::Q2K => {
            let il = idx >> 4;
            let i = idx & 15;
            let sc = blk[il];
            let qs = &blk[16..];
            let d = host_half_at(blk, 80);
            let dmin = host_half_at(blk, 82);
            let q_off = 32 * (il / 8) + 16 * (il & 1) + i;
            let sh = 2 * ((il / 2) & 3);
            let q = (qs[q_off] >> sh) & 3;
            d * ((sc & 0x0F) as f64) * (q as f64) - dmin * ((sc >> 4) as f64)
        }
        GgufQuantType::Q3K => {
            let il = idx >> 4;
            let i = idx & 15;
            let hmask = &blk[..32];
            let qs = &blk[32..96];
            let scales = &blk[96..108];
            let d_all = host_half_at(blk, 108);
            let q_off = 32 * (il / 8) + 16 * (il & 1) + i;
            let h_off = 16 * (il & 1) + i;
            let m = 1u8 << (il / 2);
            let kmask1 = if il / 4 > 1 {
                if il / 4 > 2 { 192 } else { 48 }
            } else if il / 4 > 0 {
                12
            } else {
                3
            };
            let kmask2 = if il / 8 != 0 { 0xF0u32 } else { 0x0Fu32 };
            let s2 = scales[il & 7] as u32;
            let s1 = scales[8 + (il & 3)] as u32;
            let dl_int = if ((il / 4) & 1) != 0 {
                (s2 & kmask2) | ((s1 & kmask1) << 2)
            } else {
                (s2 & kmask2) | ((s1 & kmask1) << 4)
            };
            let dl = if il < 8 {
                d_all * (dl_int as f64 - 32.0)
            } else {
                d_all * (dl_int as f64 / 16.0 - 32.0)
            };
            let sh = 2 * ((il / 2) & 3);
            let q = ((qs[q_off] >> sh) & 3) as f64;
            let sub = if (hmask[h_off] & m) != 0 { 0.0 } else { 4.0 };
            dl * (q - sub)
        }
        GgufQuantType::Q4K => {
            let il = idx >> 4;
            let i = idx & 15;
            let d = host_half_at(blk, 0);
            let dmin = host_half_at(blk, 2);
            let scales = &blk[4..16];
            let qs = &blk[16..];
            let is = (il / 4) * 2;
            let sub = il & 3;
            let (sc0, sc1) = host_scale_min_k4(is, sub / 2, scales);
            let q_off = 32 * (il / 4) + 16 * (il & 1) + i;
            let q = if sub < 2 {
                qs[q_off] & 0x0F
            } else {
                qs[q_off] >> 4
            };
            d * (sc0 as f64) * (q as f64) - dmin * (sc1 as f64)
        }
        GgufQuantType::Q5K => {
            let il = idx >> 4;
            let i = idx & 15;
            let d = host_half_at(blk, 0);
            let dmin = host_half_at(blk, 2);
            let scales = &blk[4..16];
            let qh = &blk[16..48];
            let qs = &blk[48..];
            let is = (il / 4) * 2;
            let ul = 1u8 << (il / 2);
            let sub = il & 3;
            let (sc0, sc1) = host_scale_min_k4(is, sub / 2, scales);
            let q_off = 32 * (il / 4) + 16 * (il & 1) + i;
            let h_off = 16 * (il & 1) + i;
            let lo = if sub < 2 {
                qs[q_off] & 0x0F
            } else {
                qs[q_off] >> 4
            } as u32;
            let hi = if (qh[h_off] & ul) != 0 { 16u32 } else { 0u32 };
            d * (sc0 as f64) * ((lo + hi) as f64) - dmin * (sc1 as f64)
        }
        GgufQuantType::Q6K => {
            let il = idx >> 4;
            let i = idx & 15;
            let ql = &blk[..128];
            let qh = &blk[128..192];
            let scales = &blk[192..208];
            let d_all = host_half_at(blk, 208);
            let ql_off = 64 * (il / 8) + 32 * ((il / 2) & 1) + 16 * (il & 1) + i;
            let qh_off = 32 * (il / 8) + 16 * (il & 1) + i;
            let sc = (scales[(il & 1) + 2 * (il / 2)] as i8) as f64;
            let sub = (il / 2) & 3;
            let low = if sub > 1 {
                ql[ql_off] >> 4
            } else {
                ql[ql_off] & 0x0F
            };
            let high = ((qh[qh_off] >> (2 * sub)) & 3) << 4;
            d_all * sc * ((low | high) as f64 - 32.0)
        }
        GgufQuantType::Iq4Xs => {
            let d = host_half_at(blk, 0);
            let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
            let scales_l = &blk[4..8];
            let qs = &blk[8..];
            let ib32 = idx >> 5;
            let rem = idx & 31;
            let ls = ((scales_l[ib32 / 2] >> (4 * (ib32 & 1))) & 0x0F) as i32
                | (((scales_h >> (2 * ib32)) & 3) << 4) as i32;
            let dl = d * (ls - 32) as f64;
            let b = qs[16 * ib32 + (rem & 15)];
            let nib = if rem < 16 { b & 0x0F } else { b >> 4 } as usize;
            dl * IQ4NL[nib]
        }
        GgufQuantType::Iq4Nl => {
            let d = host_half_at(blk, 0);
            let b = blk[2 + (idx & 15)];
            let nib = if idx < 16 { b & 0x0F } else { b >> 4 } as usize;
            d * IQ4NL[nib]
        }
        GgufQuantType::Iq3Xxs => {
            let d = host_half_at(blk, 0);
            let ib32 = idx >> 5;
            let rem = idx & 31;
            let il = rem >> 4;
            let j = rem & 15;
            let q3 = &blk[2 + 8 * ib32..];
            let gas = &blk[2 + 64 + 4 * ib32..];
            let aux32 = u32::from_le_bytes([gas[0], gas[1], gas[2], gas[3]]);
            let dl = d * (0.5 + (aux32 >> 28) as f64) * 0.5;
            let gword = tbl.iq3xxs[q3[4 * il + (j >> 2)] as usize] as u32;
            let gv = ((gword >> (8 * (j & 3))) & 0xFF) as f64;
            let s_idx = ((aux32 >> (14 * il + 7 * (j >> 3))) & 127) as usize;
            let sgn = if (tbl.ksigns[s_idx] & tbl.kmask[j & 7]) != 0 {
                -1.0
            } else {
                1.0
            };
            dl * gv * sgn
        }
        GgufQuantType::Iq3S => {
            let d = host_half_at(blk, 0);
            let ib32 = idx >> 5;
            let rem = idx & 31;
            let il = rem >> 4;
            let j = rem & 15;
            let qs = &blk[2 + 8 * ib32..];
            let qh = blk[2 + 64 + ib32] >> (4 * il);
            let signs = &blk[2 + 72 + 4 * ib32 + 2 * il..];
            let scales = &blk[2 + 104..];
            let dl = d * (1 + 2 * (((scales[ib32 / 2] >> (4 * (ib32 & 1))) & 0x0F) as i32)) as f64;
            let grp = j >> 2;
            let gidx = (qs[4 * il + grp] as usize) | (((qh as usize) << (8 - grp)) & 256);
            let gword = tbl.iq3s[gidx] as u32;
            let gv = ((gword >> (8 * (j & 3))) & 0xFF) as f64;
            let sgn = if (signs[j >> 3] as u64 & tbl.kmask[j & 7]) != 0 {
                -1.0
            } else {
                1.0
            };
            dl * gv * sgn
        }
        GgufQuantType::Iq2Xxs => {
            let d = host_half_at(blk, 0);
            let ib32 = idx >> 5;
            let rem = idx & 31;
            let il = rem >> 4;
            let j = rem & 15;
            let q2 = &blk[2 + 8 * ib32..];
            let aux_s = u32::from_le_bytes([q2[4], q2[5], q2[6], q2[7]]);
            let dl = d * (0.5 + (aux_s >> 28) as f64) * 0.25;
            let grp = j >> 3;
            let k = j & 7;
            let gword = tbl.iq2xxs[q2[2 * il + grp] as usize];
            let gv = ((gword >> (8 * k)) & 0xFF) as f64;
            let s_idx = ((aux_s >> (14 * il + 7 * grp)) & 127) as usize;
            let sgn = if (tbl.ksigns[s_idx] & tbl.kmask[k]) != 0 {
                -1.0
            } else {
                1.0
            };
            dl * gv * sgn
        }
        GgufQuantType::Iq2Xs => {
            let d = host_half_at(blk, 0);
            let ib32 = idx >> 5;
            let rem = idx & 31;
            let il = rem >> 4;
            let j = rem & 15;
            let q2 = &blk[2 + 8 * ib32..];
            let dl = d * (0.5 + ((blk[2 + 64 + ib32] >> (4 * il)) & 0x0F) as f64) * 0.25;
            let grp = j >> 3;
            let k = j & 7;
            let slot = 2 * il + grp;
            let qw = u16::from_le_bytes([q2[2 * slot], q2[2 * slot + 1]]) as usize;
            let gword = tbl.iq2xs[qw & 511];
            let gv = ((gword >> (8 * k)) & 0xFF) as f64;
            let sgn = if (tbl.ksigns[qw >> 9] & tbl.kmask[k]) != 0 {
                -1.0
            } else {
                1.0
            };
            dl * gv * sgn
        }
        GgufQuantType::Iq2S => {
            let d = host_half_at(blk, 0);
            let ib32 = idx >> 5;
            let rem = idx & 31;
            let il = rem >> 4;
            let j = rem & 15;
            let qs = &blk[2 + 4 * ib32 + 2 * il..];
            let signs = &qs[32..];
            let qh = blk[2 + 64 + ib32] >> (4 * il);
            let dl = d * (0.5 + ((blk[2 + 72 + ib32] >> (4 * il)) & 0x0F) as f64) * 0.25;
            let grp = j >> 3;
            let k = j & 7;
            let gidx = (qs[grp] as usize) | (((qh as usize) << (8 - 2 * grp)) & 0x300);
            let gword = tbl.iq2s[gidx];
            let gv = ((gword >> (8 * k)) & 0xFF) as f64;
            let sgn = if (signs[grp] as u64 & tbl.kmask[k]) != 0 {
                -1.0
            } else {
                1.0
            };
            dl * gv * sgn
        }
        GgufQuantType::Iq1S => {
            let d = host_half_at(blk, 0);
            let ib32 = idx >> 5;
            let rem = idx & 31;
            let il = rem >> 4;
            let j = rem & 15;
            let qs = &blk[2 + 4 * ib32 + 2 * il..];
            let qh_b = &blk[2 + 32 + 2 * ib32..];
            let qh = u16::from_le_bytes([qh_b[0], qh_b[1]]);
            let dl = d * (2 * ((qh >> 12) & 7) + 1) as f64;
            let ml = dl * if (qh & 0x8000) != 0 { -1.125 } else { -0.875 };
            let h = qh >> (6 * il);
            let grp = j >> 3;
            let k = j & 7;
            let gidx = (qs[grp] as usize) | (((h as usize) << (8 - 3 * grp)) & 0x700);
            let gword = tbl.iq1s[gidx] as u32;
            let byte = (gword >> (8 * (k & 3))) & 0xFF;
            let gv = if k < 4 { byte & 0x0F } else { byte >> 4 } as f64;
            dl * gv + ml
        }
        GgufQuantType::Iq1M => {
            let ib32 = idx >> 5;
            let rem = idx & 31;
            let il = rem >> 4;
            let j = rem & 15;
            let qs = &blk[4 * ib32 + 2 * il..];
            let qh = blk[32 + 2 * ib32 + il];
            let sc_b = &blk[48..];
            let sc = [
                u16::from_le_bytes([sc_b[0], sc_b[1]]),
                u16::from_le_bytes([sc_b[2], sc_b[3]]),
                u16::from_le_bytes([sc_b[4], sc_b[5]]),
                u16::from_le_bytes([sc_b[6], sc_b[7]]),
            ];
            let scale_u16 = (sc[0] >> 12)
                | ((sc[1] >> 8) & 0x00F0)
                | ((sc[2] >> 4) & 0x0F00)
                | (sc[3] & 0xF000);
            let d = f16::from_bits(scale_u16).to_f64();
            let dl = d * (2 * ((sc[ib32 / 2] >> (6 * (ib32 & 1) + 3 * il)) & 7) + 1) as f64;
            let grp = j >> 3;
            let k = j & 7;
            let sign_bit = if grp == 0 {
                (qh & 0x08) != 0
            } else {
                (qh & 0x80) != 0
            };
            let ml = dl * if sign_bit { -1.125 } else { -0.875 };
            let gidx = (qs[grp] as usize) | (((qh as usize) << (8 - 4 * grp)) & 0x700);
            let gword = tbl.iq1s[gidx] as u32;
            let byte = (gword >> (8 * (k & 3))) & 0xFF;
            let gv = if k < 4 { byte & 0x0F } else { byte >> 4 } as f64;
            dl * gv + ml
        }
        GgufQuantType::MxFp4 => {
            let d = host_e8m0_to_f64(blk[0]);
            let b = blk[1 + (idx & 15)];
            let nib = if idx < 16 { b & 0x0F } else { b >> 4 } as usize;
            d * MXFP4[nib]
        }
        GgufQuantType::NvFp4 => {
            let s = idx >> 4;
            let off = idx & 15;
            let d = host_ue4m3_to_f64(blk[s]);
            let b = blk[4 + 8 * s + (off & 7)];
            let nib = if off < 8 { b & 0x0F } else { b >> 4 } as usize;
            d * MXFP4[nib]
        }
        GgufQuantType::Tq1_0 => {
            let d = host_half_at(blk, 52);
            let pow3 = [1i32, 3, 9, 27, 81];
            let trit = if idx < 160 {
                let n = idx >> 5;
                let j = idx & 31;
                let q = (blk[j] as i32 * pow3[n]) as u8;
                ((q as i32 * 3) >> 8) - 1
            } else if idx < 240 {
                let s = idx - 160;
                let n = s >> 4;
                let j = s & 15;
                let q = (blk[32 + j] as i32 * pow3[n]) as u8;
                ((q as i32 * 3) >> 8) - 1
            } else {
                let s = idx - 240;
                let n = s >> 2;
                let j = s & 3;
                let q = (blk[48 + j] as i32 * pow3[n]) as u8;
                ((q as i32 * 3) >> 8) - 1
            };
            d * trit as f64
        }
        GgufQuantType::Tq2_0 => {
            let d = host_half_at(blk, 64);
            let byte = ((idx >> 7) & 1) * 32 + (idx & 31);
            let l = (idx >> 5) & 3;
            let v = (((blk[byte] >> (2 * l)) & 3) as i32) - 1;
            d * v as f64
        }
    }
}

#[test]
fn gate5_contract_gguf_all_23_formats_zero_copy_no_dequant() {
    let ctx = MetalContext::global().expect("MetalContext");
    let kernel = GgufQuantKernel::new(Arc::clone(&ctx));
    let tables = GgufHostTables::load();
    assert_eq!(GgufQuantType::ALL.len(), 23);

    let x = gen_asym(256, 707);
    let xb = MetalBuffer::from_slice(&ctx, &x, BufferUsage::Shared).unwrap();
    let yb = MetalBuffer::<f32>::zeros(&ctx, 4, BufferUsage::Shared).unwrap();
    let ymm = MetalBuffer::<f32>::zeros(&ctx, 16, BufferUsage::Shared).unwrap();
    let x4 = gen_asym(4 * 256, 708);
    let x4b = MetalBuffer::from_slice(&ctx, &x4, BufferUsage::Shared).unwrap();
    let ids = MetalBuffer::from_slice(&ctx, &[1u32, 0u32], BufferUsage::Shared).unwrap();
    let yid = MetalBuffer::<f32>::zeros(&ctx, 4, BufferUsage::Shared).unwrap();

    for &qt in &GgufQuantType::ALL {
        let qk = qt.block_elems();
        let bb = qt.block_bytes();
        let n = 4usize;
        let k = qk;
        assert_eq!(qt.row_bytes(k).unwrap(), bb);

        let mut page = Box::new(AlignedPage([0u8; 16_384]));
        let dst = &mut page.0;
        for row in 0..n {
            let b = &mut dst[row * bb..(row + 1) * bb];
            for (i, byte) in b.iter_mut().enumerate() {
                *byte = ((row * 37 + i * 29 + 13) & 0xFF) as u8;
            }
            let set_h = |buf: &mut [u8], off: usize, val: f32| {
                let bits = f16::from_f32(val).to_bits().to_le_bytes();
                buf[off] = bits[0];
                buf[off + 1] = bits[1];
            };
            match qt {
                GgufQuantType::Q4_0
                | GgufQuantType::Q5_0
                | GgufQuantType::Q8_0
                | GgufQuantType::Iq4Nl
                | GgufQuantType::Iq4Xs
                | GgufQuantType::Iq3Xxs
                | GgufQuantType::Iq3S
                | GgufQuantType::Iq2Xxs
                | GgufQuantType::Iq2Xs
                | GgufQuantType::Iq2S
                | GgufQuantType::Iq1S => set_h(b, 0, 0.0625),
                GgufQuantType::Q4_1
                | GgufQuantType::Q5_1
                | GgufQuantType::Q4K
                | GgufQuantType::Q5K => {
                    set_h(b, 0, 0.0625);
                    set_h(b, 2, 0.03125);
                }
                GgufQuantType::Q2K => {
                    set_h(b, 80, 0.0625);
                    set_h(b, 82, 0.03125);
                }
                GgufQuantType::Q3K => set_h(b, 108, 0.03125),
                GgufQuantType::Q6K => set_h(b, 208, 0.03125),
                GgufQuantType::Tq1_0 => set_h(b, 52, 0.125),
                GgufQuantType::Tq2_0 => set_h(b, 64, 0.125),
                GgufQuantType::MxFp4 => b[0] = 125,
                GgufQuantType::NvFp4 => {
                    b[0] = 0x38;
                    b[1] = 0x38;
                    b[2] = 0x38;
                    b[3] = 0x38;
                }
                GgufQuantType::Iq1M => {
                    b[49] &= 0x0F;
                    b[51] &= 0x0F;
                    b[53] = (b[53] & 0x0F) | 0xC0;
                    b[55] = (b[55] & 0x0F) | 0x20;
                }
            }
        }

        // Compute independent FP64 host reference for mul_mv (1 x n) and mul_mm (4 x n).
        let mut mv_ref = vec![0.0f64; n];
        let mut mm_ref = vec![0.0f64; 4 * n];
        for row in 0..n {
            let blk = &dst[row * bb..(row + 1) * bb];
            let mut acc0 = 0.0f64;
            for col in 0..k {
                let w = host_dequant_gguf_elem(qt, blk, col, &tables);
                acc0 += x[col] as f64 * w;
                for m in 0..4 {
                    mm_ref[m * n + row] += x4[m * k + col] as f64 * w;
                }
            }
            mv_ref[row] = acc0;
        }

        let backing = Arc::new(page);
        let slice_bytes: &[u8] = &backing.0;
        #[allow(unsafe_code)]
        // SAFETY: `backing` is immutable, 16 KiB-aligned, 16 KiB long, and retained by Metal.
        let wbuf =
            unsafe { wrap_mmap_readonly_no_copy(&ctx, slice_bytes, Arc::clone(&backing)).unwrap() };

        // 1. mul_mv_f32: full 5-gate planted-control verification!
        kernel
            .mul_mv_f32(qt, &xb, wbuf.as_metal_buffer(), 0, &yb, 1, n, k)
            .unwrap();
        let mv1 = yb.to_vec().unwrap();
        kernel
            .mul_mv_f32(qt, &xb, wbuf.as_metal_buffer(), 0, &yb, 1, n, k)
            .unwrap();
        let mv2 = yb.to_vec().unwrap();
        assert_five_gates(
            &format!("gguf_mul_mv({qt:?})"),
            &mv1,
            &mv2,
            &mv_ref,
            1e-4,
            1e-4,
        );

        // 2. mul_mm_f32: full 5-gate planted-control verification!
        kernel
            .mul_mm_f32(qt, &x4b, wbuf.as_metal_buffer(), 0, &ymm, 4, n, k)
            .unwrap();
        let mm1 = ymm.to_vec().unwrap();
        kernel
            .mul_mm_f32(qt, &x4b, wbuf.as_metal_buffer(), 0, &ymm, 4, n, k)
            .unwrap();
        let mm2 = ymm.to_vec().unwrap();
        assert_five_gates(
            &format!("gguf_mul_mm({qt:?})"),
            &mm1,
            &mm2,
            &mm_ref,
            1e-4,
            1e-4,
        );

        // 3. mul_mv_id_f32: exact expert indexing match!
        kernel
            .mul_mv_id_f32(
                qt,
                &xb,
                wbuf.as_metal_buffer(),
                0,
                &ids,
                &yid,
                1,
                2,
                k,
                2,
                2,
                true,
            )
            .unwrap();
        let mid = yid.to_vec().unwrap();
        let mid_ref = vec![mv_ref[2], mv_ref[3], mv_ref[0], mv_ref[1]];
        assert_five_gates(
            &format!("gguf_mul_mv_id({qt:?})"),
            &mid,
            &mid,
            &mid_ref,
            1e-4,
            1e-4,
        );

        // Gate 3: non-multiple K rejected explicitly
        assert!(
            kernel
                .mul_mv_f32(qt, &xb, wbuf.as_metal_buffer(), 0, &yb, 1, n, k + 1)
                .is_err()
        );
    }
}
