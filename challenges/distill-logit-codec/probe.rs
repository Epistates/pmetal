//! Allocation counts for the pure-std binary logit-cache codec and quantizer.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[allow(dead_code)]
#[path = "../../crates/pmetal-distill/src/codec.rs"]
mod codec;
use codec::{
    CompressedLogits, RECORD_TAG_FULL, RECORD_TAG_INT4_PER_TOKEN, RECORD_TAG_INT8_PER_TOKEN,
    RECORD_TAG_LEGACY_BITCODE, RECORD_TAG_SAMPLED, RECORD_TAG_TOPK_SPARSE, SHARD_FORMAT_VERSION,
    SHARD_HEADER_LEN, SHARD_INDEX_ENTRY_LEN, SHARD_MAGIC, ShardIndexEntry, SliceCursor,
    checked_mul, crc32_ieee, decode_binary_record, encode_binary_record, quantize_row,
    token_layout,
};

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

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        let bits = (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32;
        (bits * 2.0 - 1.0) * scale
    }
}

/// Independent bit-by-bit IEEE 802.3 CRC-32 oracle (no lookup table).
fn oracle_crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

/// Independent byte-exact encoder oracle for native CompressedLogits records.
fn oracle_encode(rec: &CompressedLogits) -> Vec<u8> {
    let mut out = Vec::new();
    let push_shape = |buf: &mut Vec<u8>, shape: &[i32]| {
        buf.push(shape.len() as u8);
        for &d in shape {
            buf.extend_from_slice(&d.to_le_bytes());
        }
    };
    let push_f32s = |buf: &mut Vec<u8>, vals: &[f32]| {
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    };
    let push_i32s = |buf: &mut Vec<u8>, vals: &[i32]| {
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    };
    match rec {
        CompressedLogits::Full { data, shape } => {
            out.push(RECORD_TAG_FULL);
            push_shape(&mut out, shape);
            out.extend_from_slice(&(data.len() as u64).to_le_bytes());
            push_f32s(&mut out, data);
        }
        CompressedLogits::TopKSparse {
            values,
            indices,
            k,
            shape,
        } => {
            out.push(RECORD_TAG_TOPK_SPARSE);
            push_shape(&mut out, shape);
            out.extend_from_slice(&(*k as u32).to_le_bytes());
            out.extend_from_slice(&(values.len() as u64).to_le_bytes());
            push_f32s(&mut out, values);
            push_i32s(&mut out, indices);
        }
        CompressedLogits::Int8PerToken {
            quant,
            per_token_meta,
            shape,
        } => {
            out.push(RECORD_TAG_INT8_PER_TOKEN);
            push_shape(&mut out, shape);
            out.extend_from_slice(&(quant.len() as u64).to_le_bytes());
            out.extend_from_slice(quant);
            out.extend_from_slice(&(per_token_meta.len() as u64).to_le_bytes());
            push_f32s(&mut out, per_token_meta);
        }
        CompressedLogits::Int4PerToken {
            packed,
            per_token_meta,
            shape,
        } => {
            out.push(RECORD_TAG_INT4_PER_TOKEN);
            push_shape(&mut out, shape);
            out.extend_from_slice(&(packed.len() as u64).to_le_bytes());
            out.extend_from_slice(packed);
            out.extend_from_slice(&(per_token_meta.len() as u64).to_le_bytes());
            push_f32s(&mut out, per_token_meta);
        }
        CompressedLogits::Sampled {
            probs,
            indices,
            slots,
            shape,
            temperature,
        } => {
            out.push(RECORD_TAG_SAMPLED);
            push_shape(&mut out, shape);
            out.extend_from_slice(&(*slots as u32).to_le_bytes());
            out.extend_from_slice(&temperature.to_le_bytes());
            out.extend_from_slice(&(probs.len() as u64).to_le_bytes());
            push_f32s(&mut out, probs);
            push_i32s(&mut out, indices);
        }
        _ => unreachable!("oracle_encode handles native variants only"),
    }
    out
}

fn oracle_quantize_row(row: &[f32], levels: f32) -> (f32, f32, Vec<u8>) {
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for &v in row {
        if v < min {
            min = v;
        }
        if v > max {
            max = v;
        }
    }
    let levels_f64 = f64::from(levels);
    let scale_f64 = if max > min {
        (f64::from(max) - f64::from(min)) / levels_f64
    } else {
        1.0
    };
    let scale = if scale_f64.is_finite() && scale_f64 > 0.0 {
        scale_f64 as f32
    } else {
        1.0
    };
    let codes = row
        .iter()
        .map(|&v| {
            ((f64::from(v) - f64::from(min)) / scale_f64)
                .round()
                .clamp(0.0, levels_f64) as u8
        })
        .collect();
    (scale, min, codes)
}

fn assert_records_bit_exact(actual: &CompressedLogits, expected: &CompressedLogits) {
    let eq_f32 = |a: &[f32], b: &[f32]| {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    };
    match (actual, expected) {
        (
            CompressedLogits::Full {
                data: ad,
                shape: ash,
            },
            CompressedLogits::Full {
                data: ed,
                shape: esh,
            },
        ) => {
            assert_eq!(ash, esh);
            assert!(eq_f32(ad, ed));
        }
        (
            CompressedLogits::TopKSparse {
                values: av,
                indices: ai,
                k: ak,
                shape: ash,
            },
            CompressedLogits::TopKSparse {
                values: ev,
                indices: ei,
                k: ek,
                shape: esh,
            },
        ) => {
            assert_eq!((ak, ash, ai), (ek, esh, ei));
            assert!(eq_f32(av, ev));
        }
        (
            CompressedLogits::Int8PerToken {
                quant: aq,
                per_token_meta: am,
                shape: ash,
            },
            CompressedLogits::Int8PerToken {
                quant: eq,
                per_token_meta: em,
                shape: esh,
            },
        ) => {
            assert_eq!((aq, ash), (eq, esh));
            assert!(eq_f32(am, em));
        }
        (
            CompressedLogits::Int4PerToken {
                packed: ap,
                per_token_meta: am,
                shape: ash,
            },
            CompressedLogits::Int4PerToken {
                packed: ep,
                per_token_meta: em,
                shape: esh,
            },
        ) => {
            assert_eq!((ap, ash), (ep, esh));
            assert!(eq_f32(am, em));
        }
        (
            CompressedLogits::Sampled {
                probs: ap,
                indices: ai,
                slots: asl,
                shape: ash,
                temperature: at,
            },
            CompressedLogits::Sampled {
                probs: ep,
                indices: ei,
                slots: esl,
                shape: esh,
                temperature: et,
            },
        ) => {
            assert_eq!((asl, ash, ai), (esl, esh, ei));
            assert_eq!(at.to_bits(), et.to_bits());
            assert!(eq_f32(ap, ep));
        }
        _ => panic!("record variant mismatch"),
    }
}

fn verify_guards() {
    assert_eq!(SHARD_MAGIC, *b"PMLOGIT1");
    assert_eq!(SHARD_FORMAT_VERSION, 1);
    assert_eq!(SHARD_HEADER_LEN, 48);
    assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
    assert_eq!(crc32_ieee(b""), oracle_crc32(b""));

    // Index entry truncation.
    assert!(ShardIndexEntry::decode(&[0u8; SHARD_INDEX_ENTRY_LEN - 1]).is_err());

    // Overflow helpers.
    assert!(checked_mul(usize::MAX, 2, "test").is_err());
    assert!(token_layout(&[]).is_err());
    assert!(token_layout(&[0, 4]).is_err());
    assert!(token_layout(&[2, -3]).is_err());
    assert!(token_layout(&[i32::MAX, i32::MAX, i32::MAX, 4]).is_err());
    let mut cur = SliceCursor::new(&[1u8, 2, 3]);
    assert_eq!(cur.pos(), 0);
    assert_eq!(cur.read_u8().unwrap(), 1);
    assert_eq!(cur.pos(), 1);
    assert!(cur.take(usize::MAX).is_err());
    assert!(cur.read_u32().is_err());

    // Unknown tag and legacy tag rejected by pure-std codec.
    assert!(decode_binary_record(&[]).is_err());
    assert!(decode_binary_record(&[250u8]).is_err());
    assert!(decode_binary_record(&[RECORD_TAG_LEGACY_BITCODE, 0, 0, 0, 0, 0, 0, 0, 0]).is_err());

    // Legacy variants validated, refused by native encoder.
    let legacy_topk = CompressedLogits::TopK {
        values: vec![1.0, 2.0],
        indices: vec![0, 1],
        num_tokens: 1,
        k: 2,
    };
    assert!(legacy_topk.validate_record().is_ok());
    assert!(encode_binary_record(&legacy_topk).is_err());

    let bad_legacy_topk = CompressedLogits::TopK {
        values: vec![],
        indices: vec![],
        num_tokens: 1,
        k: 0,
    };
    assert!(bad_legacy_topk.validate_record().is_err());

    let legacy_int8_global = CompressedLogits::Int8 {
        data: vec![1, 2, 3, 4],
        scale: 0.5,
        zero_point: -1.0,
        shape: vec![2, 2],
    };
    assert!(legacy_int8_global.validate_record().is_ok());
    assert!(encode_binary_record(&legacy_int8_global).is_err());

    let legacy_int8_nan = CompressedLogits::Int8 {
        data: vec![0u8; 4 + 2 * 8],
        scale: f32::NAN,
        zero_point: 0.0,
        shape: vec![2, 2],
    };
    assert!(legacy_int8_nan.validate_record().is_ok());
    let bad_legacy_int8_nan = CompressedLogits::Int8 {
        data: vec![0u8; 4],
        scale: f32::NAN,
        zero_point: 0.0,
        shape: vec![2, 2],
    };
    assert!(bad_legacy_int8_nan.validate_record().is_err());

    let legacy_int4 = CompressedLogits::Int4 {
        data: vec![0x12, 0x03],
        scale: 1.0,
        zero_point: 0.0,
        shape: vec![1, 3],
    };
    assert!(legacy_int4.validate_record().is_ok());
    assert!(encode_binary_record(&legacy_int4).is_err());

    // Native validation guards (lengths, bounds, NaN, Inf, negative probs, temperature).
    assert!(
        (CompressedLogits::Full {
            data: vec![1.0; 3],
            shape: vec![2, 2],
        })
        .validate_record()
        .is_err()
    );
    assert!(
        (CompressedLogits::TopKSparse {
            values: vec![1.0],
            indices: vec![4],
            k: 1,
            shape: vec![1, 4],
        })
        .validate_record()
        .is_err()
    );
    assert!(
        (CompressedLogits::TopKSparse {
            values: vec![1.0; 5],
            indices: vec![0; 5],
            k: 5,
            shape: vec![1, 4],
        })
        .validate_record()
        .is_err()
    );
    assert!(
        (CompressedLogits::TopKSparse {
            values: vec![1.0],
            indices: vec![-1],
            k: 1,
            shape: vec![1, 4],
        })
        .validate_record()
        .is_err()
    );
    assert!(
        (CompressedLogits::Int8PerToken {
            quant: vec![0; 4],
            per_token_meta: vec![1.0; 3],
            shape: vec![2, 2],
        })
        .validate_record()
        .is_err()
    );
    assert!(
        (CompressedLogits::Int4PerToken {
            packed: vec![0; 1],
            per_token_meta: vec![1.0; 2],
            shape: vec![1, 3],
        })
        .validate_record()
        .is_err()
    );
    for bad_temp in [0.0_f32, -1.5, f32::NAN, f32::INFINITY] {
        assert!(
            (CompressedLogits::Sampled {
                probs: vec![1.0],
                indices: vec![0],
                slots: 1,
                shape: vec![1, 4],
                temperature: bad_temp,
            })
            .validate_record()
            .is_err()
        );
    }
    for bad_prob in [-0.01_f32, f32::NAN, f32::INFINITY] {
        assert!(
            (CompressedLogits::Sampled {
                probs: vec![bad_prob],
                indices: vec![0],
                slots: 1,
                shape: vec![1, 4],
                temperature: 1.0,
            })
            .validate_record()
            .is_err()
        );
    }

    // Truncation and trailing-byte rejection on every native record tag.
    let samples = [
        CompressedLogits::Full {
            data: vec![1.0, -2.0, 3.5, 4.25],
            shape: vec![2, 2],
        },
        CompressedLogits::TopKSparse {
            values: vec![4.0, 2.0, 3.0, 1.0],
            indices: vec![3, 1, 2, 0],
            k: 2,
            shape: vec![2, 4],
        },
        CompressedLogits::Int8PerToken {
            quant: vec![0, 127, 255, 64],
            per_token_meta: vec![0.1, -1.0, 0.2, -2.0],
            shape: vec![2, 2],
        },
        CompressedLogits::Int4PerToken {
            packed: vec![0xA1, 0x05],
            per_token_meta: vec![0.5, -3.0],
            shape: vec![1, 3],
        },
        CompressedLogits::Sampled {
            probs: vec![0.75, 0.25],
            indices: vec![2, 0],
            slots: 2,
            shape: vec![1, 4],
            temperature: 1.5,
        },
    ];
    for rec in &samples {
        let mut encoded = encode_binary_record(rec).unwrap();
        for cut in 0..encoded.len() {
            assert!(
                decode_binary_record(&encoded[..cut]).is_err(),
                "accepted truncated record at cut {cut}"
            );
        }
        encoded.push(0xAA);
        assert!(
            decode_binary_record(&encoded).is_err(),
            "accepted trailing byte"
        );
    }

    // Overflowing vector count in wire payload must fail cleanly instead of panicking.
    let mut bad_len = vec![RECORD_TAG_FULL, 1, 1, 0, 0, 0];
    bad_len.extend_from_slice(&u64::MAX.to_le_bytes());
    assert!(decode_binary_record(&bad_len).is_err());
}

fn build_records(seed: u64) -> (Vec<CompressedLogits>, Vec<Vec<f32>>) {
    let mut rng = SplitMix64(seed);
    let mut records = Vec::new();
    let mut rows = Vec::new();

    for i in 0..40 {
        let rec = match i % 5 {
            0 => {
                let b = 1 + (i % 3);
                let t = 2 + (i % 5);
                let v = 16 + (i % 19);
                let shape = vec![b as i32, t as i32, v as i32];
                let data: Vec<f32> = (0..b * t * v).map(|_| rng.next_f32(12.0)).collect();
                CompressedLogits::Full { data, shape }
            }
            1 => {
                let t = 3 + (i % 7);
                let v = 128 + i * 3;
                let k = 8 + (i % 9);
                let shape = vec![1, t as i32, v as i32];
                let values: Vec<f32> = (0..t * k).map(|_| rng.next_f32(8.0)).collect();
                let indices: Vec<i32> = (0..t * k).map(|_| rng.next_usize(v) as i32).collect();
                CompressedLogits::TopKSparse {
                    values,
                    indices,
                    k,
                    shape,
                }
            }
            2 => {
                let t = 2 + (i % 6);
                let v = 32 + (i % 23);
                let shape = vec![t as i32, v as i32];
                let quant: Vec<u8> = (0..t * v).map(|_| rng.next_usize(256) as u8).collect();
                let per_token_meta: Vec<f32> = (0..t * 2).map(|_| rng.next_f32(2.0)).collect();
                CompressedLogits::Int8PerToken {
                    quant,
                    per_token_meta,
                    shape,
                }
            }
            3 => {
                let t = 3 + (i % 5);
                let v = 31 + (i % 18); // includes odd total_elems for nibble packing
                let shape = vec![t as i32, v as i32];
                let packed_len = (t * v).div_ceil(2);
                let packed: Vec<u8> = (0..packed_len).map(|_| rng.next_usize(256) as u8).collect();
                let per_token_meta: Vec<f32> = (0..t * 2).map(|_| rng.next_f32(2.0)).collect();
                CompressedLogits::Int4PerToken {
                    packed,
                    per_token_meta,
                    shape,
                }
            }
            _ => {
                let t = 2 + (i % 6);
                let v = 64 + i * 2;
                let slots = 4 + (i % 9);
                let shape = vec![1, t as i32, v as i32];
                let probs: Vec<f32> = (0..t * slots)
                    .map(|j| {
                        if j % slots == 0 {
                            0.5
                        } else {
                            0.5 / (slots - 1) as f32
                        }
                    })
                    .collect();
                let indices: Vec<i32> = (0..t * slots).map(|_| rng.next_usize(v) as i32).collect();
                CompressedLogits::Sampled {
                    probs,
                    indices,
                    slots,
                    shape,
                    temperature: 0.7 + (i % 5) as f32 * 0.35,
                }
            }
        };
        records.push(rec);
    }

    for i in 0..24 {
        let len = 17 + (i * 11) % 128;
        let row = if i % 6 == 0 {
            vec![2.5_f32; len] // constant row
        } else if i % 6 == 1 {
            (0..len).map(|_| rng.next_f32(500.0)).collect()
        } else {
            (0..len).map(|_| rng.next_f32(6.0)).collect()
        };
        rows.push(row);
    }

    (records, rows)
}

#[inline(never)]
fn run_round(seed: u64) -> usize {
    let (records, rows) = build_records(seed);

    // Precompute oracle encoded bytes, CRCs, and quantization results outside measurement.
    let expected_encoded: Vec<Vec<u8>> = records.iter().map(oracle_encode).collect();
    let expected_crcs: Vec<u32> = expected_encoded.iter().map(|b| oracle_crc32(b)).collect();
    let expected_q8: Vec<(f32, f32, Vec<u8>)> =
        rows.iter().map(|r| oracle_quantize_row(r, 255.0)).collect();
    let expected_q4: Vec<(f32, f32, Vec<u8>)> =
        rows.iter().map(|r| oracle_quantize_row(r, 15.0)).collect();

    let mut encoded_out = Vec::with_capacity(records.len());
    let mut decoded_out = Vec::with_capacity(records.len());
    let mut index_buf = Vec::with_capacity(records.len() * SHARD_INDEX_ENTRY_LEN);
    let mut crc_out = Vec::with_capacity(records.len());
    let mut q8_codes = Vec::with_capacity(rows.iter().map(Vec::len).sum());
    let mut q4_codes = Vec::with_capacity(rows.iter().map(Vec::len).sum());
    let mut q8_meta = Vec::with_capacity(rows.len());
    let mut q4_meta = Vec::with_capacity(rows.len());

    let live_before = LIVE.load(Relaxed);
    let bytes_before = BYTES.load(Relaxed);

    for (seq_id, rec) in records.iter().enumerate() {
        let encoded = encode_binary_record(black_box(rec)).unwrap();
        let crc = black_box(crc32_ieee(black_box(&encoded)));
        let entry = ShardIndexEntry {
            sequence_id: seq_id as u64,
            offset: (48 + seq_id * 128) as u64,
            length: encoded.len() as u32,
            crc32: crc,
        };
        entry.encode(&mut index_buf);
        let decoded = decode_binary_record(black_box(&encoded)).unwrap();
        encoded_out.push(encoded);
        crc_out.push(crc);
        decoded_out.push(decoded);
    }

    for (i, chunk) in index_buf
        .as_chunks::<SHARD_INDEX_ENTRY_LEN>()
        .0
        .iter()
        .enumerate()
    {
        let parsed = black_box(ShardIndexEntry::decode(black_box(chunk)).unwrap());
        assert_eq!(parsed.sequence_id, i as u64);
        assert_eq!(parsed.crc32, expected_crcs[i]);
    }

    for row in &rows {
        let meta8 = quantize_row(black_box(row), 255.0, |q| q8_codes.push(q));
        let meta4 = quantize_row(black_box(row), 15.0, |q| q4_codes.push(q));
        q8_meta.push(black_box(meta8));
        q4_meta.push(black_box(meta4));
    }

    let score = BYTES.load(Relaxed) - bytes_before;

    assert_eq!(black_box(&encoded_out), &expected_encoded);
    assert_eq!(black_box(&crc_out), &expected_crcs);
    for (act, exp) in decoded_out.iter().zip(&records) {
        assert_records_bit_exact(act, exp);
    }

    let mut off8 = 0usize;
    let mut off4 = 0usize;
    for (i, row) in rows.iter().enumerate() {
        let (es8, ez8, ref ec8) = expected_q8[i];
        let (es4, ez4, ref ec4) = expected_q4[i];
        assert_eq!(q8_meta[i].0.to_bits(), es8.to_bits());
        assert_eq!(q8_meta[i].1.to_bits(), ez8.to_bits());
        assert_eq!(&q8_codes[off8..off8 + row.len()], ec8.as_slice());
        assert_eq!(q4_meta[i].0.to_bits(), es4.to_bits());
        assert_eq!(q4_meta[i].1.to_bits(), ez4.to_bits());
        assert_eq!(&q4_codes[off4..off4 + row.len()], ec4.as_slice());
        off8 += row.len();
        off4 += row.len();
    }

    encoded_out.clear();
    decoded_out.clear();
    index_buf.clear();
    crc_out.clear();
    q8_codes.clear();
    q4_codes.clear();
    q8_meta.clear();
    q4_meta.clear();
    assert!(
        LIVE.load(Relaxed) <= live_before,
        "heap leak detected: before={live_before}, after={}",
        LIVE.load(Relaxed)
    );
    score
}

fn main() {
    verify_guards();
    let mut score = run_round(0x51a7_c0de_1234_5678);
    score += run_round(0xd1b5_4a32_d192_ed03);
    println!("{{\"score\":{score}}}");
}
