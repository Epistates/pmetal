//! Count requested heap bytes across `wav_header_frames`, `read_wav`
//! (8/16/24/32-bit PCM, 32-bit float, `FORMAT_EXTENSIBLE`), and `Wav::mono`,
//! verified against bit-exact golden sample arrays and error rejection cases.
use std::alloc::{GlobalAlloc, Layout, System};
use std::fmt;
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

mod error {
    use super::fmt;

    pub type Result<T> = std::result::Result<T, VocoderError>;

    #[derive(Debug)]
    #[allow(dead_code)]
    pub enum VocoderError {
        Audio(String),
    }

    impl fmt::Display for VocoderError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match self {
                Self::Audio(msg) => write!(f, "Audio error: {msg}"),
            }
        }
    }

    impl std::error::Error for VocoderError {}
}

#[path = "../../crates/pmetal-vocoder/src/audio/wav.rs"]
mod wav;

use wav::{read_wav, wav_header_frames, write_wav_pcm16};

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
}

const FORMAT_PCM: u16 = 1;
const FORMAT_FLOAT: u16 = 3;
const FORMAT_EXTENSIBLE: u16 = 0xFFFE;

// Standard KSDATAFORMAT_SUBTYPE tail bytes following the 2-byte sub-format tag.
const SUBFORMAT_TAIL: [u8; 14] = [
    0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

fn build_wav_bytes(
    tag: u16,
    channels: u16,
    rate: u32,
    bits: u16,
    data: &[u8],
    extensible_subtag: Option<u16>,
    declared_data_len: Option<u32>,
    include_odd_list: bool,
) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    if include_odd_list {
        // Odd-sized metadata chunk with 1-byte RIFF pad.
        out.extend_from_slice(b"LIST");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&[b'I', b'N', b'F', 0]);
    }
    let byte_align = channels.saturating_mul(bits / 8);
    let byte_rate = rate.saturating_mul(u32::from(byte_align));
    out.extend_from_slice(b"fmt ");
    if let Some(sub) = extensible_subtag {
        out.extend_from_slice(&40u32.to_le_bytes());
        out.extend_from_slice(&FORMAT_EXTENSIBLE.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&byte_align.to_le_bytes());
        out.extend_from_slice(&bits.to_le_bytes());
        out.extend_from_slice(&22u16.to_le_bytes()); // cbSize
        out.extend_from_slice(&bits.to_le_bytes()); // validBitsPerSample
        out.extend_from_slice(&0u32.to_le_bytes()); // channelMask
        out.extend_from_slice(&sub.to_le_bytes());
        out.extend_from_slice(&SUBFORMAT_TAIL);
    } else {
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&byte_align.to_le_bytes());
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out.extend_from_slice(b"data");
    let dlen = declared_data_len.unwrap_or(data.len() as u32);
    out.extend_from_slice(&dlen.to_le_bytes());
    out.extend_from_slice(data);
    let riff_size = (out.len().saturating_sub(8)) as u32;
    out[4..8].copy_from_slice(&riff_size.to_le_bytes());
    out
}

fn golden_decode(eff_tag: u16, bits: u16, channels: u16, data: &[u8]) -> (Vec<f32>, Vec<f32>) {
    let mut samples = match (eff_tag, bits) {
        (FORMAT_PCM, 8) => data
            .iter()
            .map(|&b| (f32::from(b) - 128.0) / 128.0)
            .collect::<Vec<_>>(),
        (FORMAT_PCM, 16) => data
            .chunks_exact(2)
            .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0)
            .collect::<Vec<_>>(),
        (FORMAT_PCM, 24) => data
            .chunks_exact(3)
            .map(|c| (i32::from_le_bytes([0, c[0], c[1], c[2]]) >> 8) as f32 / 8_388_608.0)
            .collect::<Vec<_>>(),
        (FORMAT_PCM, 32) => data
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32 / 2_147_483_648.0)
            .collect::<Vec<_>>(),
        (FORMAT_FLOAT, 32) => data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect::<Vec<_>>(),
        _ => panic!("unsupported golden format"),
    };
    let ch = usize::from(channels);
    let whole = samples.len() - samples.len() % ch;
    samples.truncate(whole);
    let mono = if ch == 1 {
        samples.clone()
    } else {
        samples
            .chunks_exact(ch)
            .map(|f| f.iter().sum::<f32>() / ch as f32)
            .collect()
    };
    (samples, mono)
}

struct WavCase {
    label: &'static str,
    bytes: Vec<u8>,
    sample_rate: u32,
    channels: u16,
    frames: usize,
    golden: Vec<f32>,
    golden_mono: Vec<f32>,
}

fn make_case(
    label: &'static str,
    tag: u16,
    ext_subtag: Option<u16>,
    channels: u16,
    rate: u32,
    bits: u16,
    data: Vec<u8>,
    declared_data_len: Option<u32>,
) -> WavCase {
    let eff_tag = ext_subtag.unwrap_or(tag);
    let bytes = build_wav_bytes(
        tag,
        channels,
        rate,
        bits,
        &data,
        ext_subtag,
        declared_data_len,
        true,
    );
    let (golden, golden_mono) = golden_decode(eff_tag, bits, channels, &data);
    let frames = golden.len() / usize::from(channels);
    WavCase {
        label,
        bytes,
        sample_rate: rate,
        channels,
        frames,
        golden,
        golden_mono,
    }
}

fn build_cases(seed: u64) -> Vec<WavCase> {
    let mut rng = SplitMix64(seed);
    let mut cases = Vec::with_capacity(11);

    // 1. 8-bit PCM mono (includes 0, 128, 192, 255 boundaries).
    let mut d8 = vec![0u8, 128, 192, 255];
    for _ in 4..512 {
        d8.push((rng.next_u64() & 0xff) as u8);
    }
    cases.push(make_case("pcm8_mono", FORMAT_PCM, None, 1, 16_000, 8, d8, None));

    // 2. 16-bit PCM mono (includes extreme values).
    let mut d16m = Vec::with_capacity(1024 * 2);
    for s in [0i16, 1, -1, 16384, -16384, 32767, -32768, 1234] {
        d16m.extend_from_slice(&s.to_le_bytes());
    }
    for _ in 8..1024 {
        d16m.extend_from_slice(&(rng.next_u64() as i16).to_le_bytes());
    }
    cases.push(make_case("pcm16_mono", FORMAT_PCM, None, 1, 24_000, 16, d16m, None));

    // 3. 16-bit PCM stereo.
    let mut d16s = Vec::with_capacity(1024 * 4);
    for s in [16384i16, -16384, 16384, 16384, -32768, 32767] {
        d16s.extend_from_slice(&s.to_le_bytes());
    }
    for _ in 3..1024 {
        for _ in 0..2 {
            d16s.extend_from_slice(&(rng.next_u64() as i16).to_le_bytes());
        }
    }
    cases.push(make_case("pcm16_stereo", FORMAT_PCM, None, 2, 48_000, 16, d16s, None));

    // 4. 24-bit PCM mono (checks sign extension on 0x80).
    let mut d24m = Vec::with_capacity(1024 * 3);
    for b in [
        [0u8, 0, 0],
        [0xFF, 0xFF, 0x7F],
        [0x00, 0x00, 0x80],
        [0x00, 0x00, 0x40],
        [0x01, 0x02, 0xFE],
    ] {
        d24m.extend_from_slice(&b);
    }
    for _ in 5..1024 {
        let v = rng.next_u64();
        d24m.extend_from_slice(&[v as u8, (v >> 8) as u8, (v >> 16) as u8]);
    }
    cases.push(make_case("pcm24_mono", FORMAT_PCM, None, 1, 22_050, 24, d24m, None));

    // 5. 24-bit PCM 3-channel.
    let mut d24t = Vec::with_capacity(512 * 9);
    for _ in 0..512 * 3 {
        let v = rng.next_u64();
        d24t.extend_from_slice(&[v as u8, (v >> 8) as u8, (v >> 16) as u8]);
    }
    cases.push(make_case("pcm24_3ch", FORMAT_PCM, None, 3, 44_100, 24, d24t, None));

    // 6. 32-bit PCM mono.
    let mut d32m = Vec::with_capacity(1024 * 4);
    for s in [0i32, 1, -1, 0x4000_0000, i32::MAX, i32::MIN] {
        d32m.extend_from_slice(&s.to_le_bytes());
    }
    for _ in 6..1024 {
        d32m.extend_from_slice(&(rng.next_u64() as i32).to_le_bytes());
    }
    cases.push(make_case("pcm32_mono", FORMAT_PCM, None, 1, 48_000, 32, d32m, None));

    // 7. 32-bit float mono (includes +0.0 and -0.0).
    let mut dfm = Vec::with_capacity(1024 * 4);
    for f in [0.0f32, -0.0, 0.5, -0.5, 1.0, -1.0, 0.125] {
        dfm.extend_from_slice(&f.to_le_bytes());
    }
    for _ in 7..1024 {
        let v = ((rng.next_u64() % 200_001) as f32 - 100_000.0) / 100_000.0;
        dfm.extend_from_slice(&v.to_le_bytes());
    }
    cases.push(make_case("f32_mono", FORMAT_FLOAT, None, 1, 24_000, 32, dfm, None));

    // 8. 32-bit float stereo.
    let mut dfs = Vec::with_capacity(512 * 8);
    for _ in 0..512 * 2 {
        let v = ((rng.next_u64() % 200_001) as f32 - 100_000.0) / 100_000.0;
        dfs.extend_from_slice(&v.to_le_bytes());
    }
    cases.push(make_case("f32_stereo", FORMAT_FLOAT, None, 2, 48_000, 32, dfs, None));

    // 9. FORMAT_EXTENSIBLE 24-bit PCM stereo.
    let mut dext24 = Vec::with_capacity(512 * 6);
    for _ in 0..512 * 2 {
        let v = rng.next_u64();
        dext24.extend_from_slice(&[v as u8, (v >> 8) as u8, (v >> 16) as u8]);
    }
    cases.push(make_case(
        "ext_pcm24_stereo",
        FORMAT_EXTENSIBLE,
        Some(FORMAT_PCM),
        2,
        48_000,
        24,
        dext24,
        None,
    ));

    // 10. FORMAT_EXTENSIBLE 32-bit float 4-channel.
    let mut dextf = Vec::with_capacity(256 * 16);
    for _ in 0..256 * 4 {
        let v = ((rng.next_u64() % 200_001) as f32 - 100_000.0) / 100_000.0;
        dextf.extend_from_slice(&v.to_le_bytes());
    }
    cases.push(make_case(
        "ext_f32_4ch",
        FORMAT_EXTENSIBLE,
        Some(FORMAT_FLOAT),
        4,
        16_000,
        32,
        dextf,
        None,
    ));

    // 11. Cut-off 16-bit stereo recording: declares 100,000 bytes past EOF and ends mid-frame.
    let mut dcut = Vec::with_capacity(128 * 4 + 3);
    for _ in 0..128 * 2 {
        dcut.extend_from_slice(&(rng.next_u64() as i16).to_le_bytes());
    }
    dcut.extend_from_slice(&[0x12, 0x34, 0x56]); // partial frame dropped cleanly
    cases.push(make_case(
        "cutoff_pcm16_stereo",
        FORMAT_PCM,
        None,
        2,
        8_000,
        16,
        dcut,
        Some(100_000),
    ));

    cases
}

fn check_error_and_writer_cases() {
    // Empty and non-RIFF inputs.
    assert!(wav_header_frames(b"").is_err());
    assert!(read_wav(b"").is_err());
    assert!(
        read_wav(b"not a wav at all")
            .unwrap_err()
            .to_string()
            .contains("RIFF")
    );
    assert!(wav_header_frames(b"not a wav at all").is_err());

    // Wrong form type.
    let mut avi = build_wav_bytes(FORMAT_PCM, 1, 16_000, 16, &[0; 4], None, None, false);
    avi[8..12].copy_from_slice(b"AVI ");
    assert!(wav_header_frames(&avi).is_err());
    assert!(read_wav(&avi).is_err());

    // Missing chunks.
    assert_eq!(wav_header_frames(b"RIFF\x04\x00\x00\x00WAVE").unwrap(), None);
    assert!(read_wav(b"RIFF\x04\x00\x00\x00WAVE").unwrap_err().to_string().contains("fmt"));

    let mut no_data = build_wav_bytes(FORMAT_PCM, 1, 16_000, 16, &[0; 4], None, None, false);
    no_data.truncate(no_data.len() - 12);
    assert_eq!(wav_header_frames(&no_data).unwrap(), None);
    assert!(read_wav(&no_data).unwrap_err().to_string().contains("data"));

    // Short fmt chunk (< 16 bytes).
    let mut short_fmt = Vec::new();
    short_fmt.extend_from_slice(b"RIFF\x1b\x00\x00\x00WAVEfmt ");
    short_fmt.extend_from_slice(&15u32.to_le_bytes());
    short_fmt.extend_from_slice(&[0u8; 15]);
    assert!(wav_header_frames(&short_fmt).is_err());
    assert!(read_wav(&short_fmt).is_err());

    // Short FORMAT_EXTENSIBLE fmt chunk (< 26 bytes).
    let mut short_ext = Vec::new();
    short_ext.extend_from_slice(b"RIFF\x25\x00\x00\x00WAVEfmt ");
    short_ext.extend_from_slice(&25u32.to_le_bytes());
    short_ext.extend_from_slice(&FORMAT_EXTENSIBLE.to_le_bytes());
    short_ext.extend_from_slice(&[0u8; 23]);
    assert!(wav_header_frames(&short_ext).is_err());
    assert!(read_wav(&short_ext).is_err());

    // Zero channels / zero sample rate.
    let zero_ch = build_wav_bytes(FORMAT_PCM, 0, 16_000, 16, &[0; 4], None, None, false);
    assert_eq!(wav_header_frames(&zero_ch).unwrap(), None);
    assert!(read_wav(&zero_ch).is_err());
    let zero_sr = build_wav_bytes(FORMAT_PCM, 1, 0, 16, &[0; 4], None, None, false);
    assert_eq!(wav_header_frames(&zero_sr).unwrap(), None);
    assert!(read_wav(&zero_sr).is_err());

    // Unsupported codecs & bit depths.
    let adpcm = build_wav_bytes(2, 1, 8_000, 4, &[0; 4], None, None, false);
    assert_eq!(wav_header_frames(&adpcm).unwrap(), None);
    assert!(
        read_wav(&adpcm)
            .unwrap_err()
            .to_string()
            .contains("unsupported")
    );
    let pcm12 = build_wav_bytes(FORMAT_PCM, 1, 16_000, 12, &[0; 4], None, None, false);
    assert_eq!(wav_header_frames(&pcm12).unwrap(), None);
    assert!(read_wav(&pcm12).is_err());
    let f64_wav = build_wav_bytes(FORMAT_FLOAT, 1, 16_000, 64, &[0; 8], None, None, false);
    assert_eq!(wav_header_frames(&f64_wav).unwrap(), None);
    assert!(read_wav(&f64_wav).is_err());

    // Zero-length data chunk is valid.
    let empty_data = build_wav_bytes(FORMAT_PCM, 2, 16_000, 16, &[], None, None, true);
    assert_eq!(wav_header_frames(&empty_data).unwrap(), Some((0, 16_000)));
    let decoded_empty = read_wav(&empty_data).unwrap();
    assert_eq!(decoded_empty.frames(), 0);
    assert!(decoded_empty.mono().is_empty());

    // Declared u32::MAX chunk size does not overflow or panic on 64-bit targets.
    let huge = build_wav_bytes(
        FORMAT_PCM,
        1,
        16_000,
        16,
        &[0x00, 0x40, 0x00, 0xC0],
        None,
        Some(u32::MAX),
        false,
    );
    assert_eq!(wav_header_frames(&huge).unwrap(), Some((2, 16_000)));
    assert_eq!(read_wav(&huge).unwrap().samples, [0.5, -0.5]);

    // Writer round-trip parity.
    let pcm = [0i16, 1, -1, 32767, -32768, 1234, -9999];
    let encoded = write_wav_pcm16(&pcm, 24_000);
    assert_eq!(wav_header_frames(&encoded).unwrap(), Some((pcm.len(), 24_000)));
    let decoded = read_wav(&encoded).unwrap();
    assert_eq!((decoded.sample_rate, decoded.channels), (24_000, 1));
    for (&got, &want) in decoded.samples.iter().zip(&pcm) {
        assert_eq!(got.to_bits(), (f32::from(want) / 32768.0).to_bits());
    }
}

#[inline(never)]
fn run_pass(seed: u64) -> usize {
    let cases = build_cases(seed);
    let mut bytes = 0usize;
    for case in &cases {
        let live_before = LIVE.load(Relaxed);
        {
            let before = BYTES.load(Relaxed);
            let hdr = black_box(wav_header_frames(black_box(&case.bytes)))
                .expect("valid header");
            bytes += BYTES.load(Relaxed) - before;
            assert_eq!(
                hdr,
                Some((case.frames, case.sample_rate)),
                "{}: wav_header_frames mismatch",
                case.label
            );

            let before = BYTES.load(Relaxed);
            let decoded = black_box(read_wav(black_box(&case.bytes))).expect("valid wav");
            bytes += BYTES.load(Relaxed) - before;
            assert_eq!(decoded.sample_rate, case.sample_rate, "{}", case.label);
            assert_eq!(decoded.channels, case.channels, "{}", case.label);
            assert_eq!(decoded.frames(), case.frames, "{}", case.label);
            assert_eq!(decoded.samples.len(), case.golden.len(), "{}", case.label);
            for (g, w) in decoded.samples.iter().zip(&case.golden) {
                assert_eq!(g.to_bits(), w.to_bits(), "{}: sample mismatch", case.label);
            }

            let before = BYTES.load(Relaxed);
            let mono = black_box(decoded.mono());
            bytes += BYTES.load(Relaxed) - before;
            assert_eq!(mono.len(), case.golden_mono.len(), "{}", case.label);
            for (g, w) in mono.iter().zip(&case.golden_mono) {
                assert_eq!(g.to_bits(), w.to_bits(), "{}: mono mismatch", case.label);
            }
        }
        let live_after = LIVE.load(Relaxed);
        assert_eq!(
            live_after, live_before,
            "{}: heap leak detected: before={live_before}, after={live_after}",
            case.label
        );
    }
    bytes
}

fn main() {
    check_error_and_writer_cases();
    let mut bytes = run_pass(0x243f_6a88_85a3_08d3);
    bytes += run_pass(0x1319_8a2e_0370_7344);
    println!("{{\"score\":{bytes}}}");
}
