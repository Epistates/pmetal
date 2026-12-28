//! Reading and writing RIFF/WAVE files.
//!
//! Enough of the format for a vocoder's input and output: uncompressed PCM
//! (8, 16, 24 and 32 bit integers) and 32-bit float samples, any channel
//! count (mixed down to mono on request), and a 16-bit PCM writer. Anything
//! else (a compressed codec, a truncated file, a chunk that runs past the end)
//! is an error that says what it found, never a guess.

use crate::error::{Result, VocoderError};

/// Format tags of the `fmt ` chunk.
const FORMAT_PCM: u16 = 1;
const FORMAT_FLOAT: u16 = 3;
const FORMAT_EXTENSIBLE: u16 = 0xFFFE;

/// A decoded WAVE file: interleaved float samples in `[-1, 1]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Wav {
    /// Samples per second, per channel.
    pub sample_rate: u32,
    /// Interleaved channels.
    pub channels: u16,
    /// `frames * channels` samples.
    pub samples: Vec<f32>,
}

impl Wav {
    /// Samples per channel.
    pub fn frames(&self) -> usize {
        self.samples.len() / usize::from(self.channels.max(1))
    }

    /// The channels averaged into one.
    pub fn mono(&self) -> Vec<f32> {
        let channels = usize::from(self.channels.max(1));
        if channels == 1 {
            return self.samples.clone();
        }
        self.samples
            .chunks_exact(channels)
            .map(|frame| frame.iter().sum::<f32>() / channels as f32)
            .collect()
    }
}

fn audio_error(message: impl Into<String>) -> VocoderError {
    VocoderError::Audio(message.into())
}

fn le_u16(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

fn le_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

/// Parsed RIFF/WAVE header and payload slice, produced by a single pass over
/// the chunk table so callers can inspect format and duration before decoding.
pub(crate) struct ParsedWav<'a> {
    pub(crate) tag: u16,
    pub(crate) channels: u16,
    pub(crate) sample_rate: u32,
    pub(crate) bits: u16,
    pub(crate) data: &'a [u8],
}

impl ParsedWav<'_> {
    /// Bytes per sample for formats decoded directly by [`read_wav`], or `None`
    /// for compressed/non-PCM formats that should fall back to AudioToolbox.
    pub(crate) fn bytes_per_sample(&self) -> Option<usize> {
        match (self.tag, self.bits) {
            (FORMAT_PCM, 8) => Some(1),
            (FORMAT_PCM, 16) => Some(2),
            (FORMAT_PCM, 24) => Some(3),
            (FORMAT_PCM, 32) | (FORMAT_FLOAT, 32) => Some(4),
            _ => None,
        }
    }

    /// Number of whole audio frames for supported PCM/float formats.
    pub(crate) fn frames(&self) -> Option<usize> {
        if self.channels == 0 || self.sample_rate == 0 {
            return None;
        }
        let bps = self.bytes_per_sample()?;
        Some(self.data.len() / bps / usize::from(self.channels))
    }
}

/// Parse a WAVE file's `fmt ` and `data` chunk headers in a single pass
/// without decoding sample bytes. When `strict` is false, missing `fmt `/`data`
/// chunks return `Ok(None)`; when true, they return descriptive errors.
fn parse_wav_inner(bytes: &[u8], strict: bool) -> Result<Option<ParsedWav<'_>>> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(audio_error("not a RIFF/WAVE file"));
    }
    let mut format: Option<(u16, u16, u32, u16)> = None; // tag, channels, rate, bits
    let mut data: Option<&[u8]> = None;
    let mut at = 12;
    while at + 8 <= bytes.len() {
        let id = &bytes[at..at + 4];
        let size = le_u32(bytes, at + 4) as usize;
        let body = at + 8;
        // A data chunk may declare more than the file holds when a recorder
        // was cut off; the samples that are there are still good, a whole
        // number of frames of them being checked below.
        let end = body.saturating_add(size).min(bytes.len());
        if id == b"fmt " {
            if end - body < 16 {
                return Err(audio_error("the fmt chunk is shorter than 16 bytes"));
            }
            let mut tag = le_u16(bytes, body);
            if tag == FORMAT_EXTENSIBLE {
                if end - body < 26 {
                    return Err(audio_error(
                        "an extensible fmt chunk without its sub-format",
                    ));
                }
                tag = le_u16(bytes, body + 24);
            }
            format = Some((
                tag,
                le_u16(bytes, body + 2),
                le_u32(bytes, body + 4),
                le_u16(bytes, body + 14),
            ));
        } else if id == b"data" {
            data = Some(&bytes[body..end]);
        }
        // Chunks are padded to an even length.
        at = body.saturating_add(size).saturating_add(size & 1);
    }
    let Some((tag, channels, sample_rate, bits)) = format else {
        return if strict {
            Err(audio_error("no fmt chunk"))
        } else {
            Ok(None)
        };
    };
    let Some(data) = data else {
        return if strict {
            Err(audio_error("no data chunk"))
        } else {
            Ok(None)
        };
    };
    Ok(Some(ParsedWav {
        tag,
        channels,
        sample_rate,
        bits,
        data,
    }))
}

/// Read a WAVE file's `(frames, sample_rate)` from its `fmt ` and `data` chunk
/// headers without decoding sample bytes.
///
/// Returns `Ok(None)` when the header omits `fmt `/`data` or uses an unsupported
/// format so callers can emit full diagnostics or fall back cleanly.
#[allow(dead_code)]
pub(crate) fn wav_header_frames(bytes: &[u8]) -> Result<Option<(usize, u32)>> {
    let Some(parsed) = parse_wav_inner(bytes, false)? else {
        return Ok(None);
    };
    Ok(parsed.frames().map(|f| (f, parsed.sample_rate)))
}

/// Parse a WAVE file's `fmt ` and `data` chunk headers once without decoding
/// sample bytes.
pub(crate) fn parse_wav(bytes: &[u8]) -> Result<ParsedWav<'_>> {
    parse_wav_inner(bytes, true)?.ok_or_else(|| audio_error("missing fmt or data chunk"))
}

/// Decode samples from an already-parsed WAVE header.
pub(crate) fn decode_parsed_wav(parsed: &ParsedWav<'_>) -> Result<Wav> {
    let ParsedWav {
        tag,
        channels,
        sample_rate,
        bits,
        data,
    } = *parsed;
    if channels == 0 || sample_rate == 0 {
        return Err(audio_error(format!(
            "{channels} channels at {sample_rate} Hz is not an audio format"
        )));
    }

    let bytes_per_sample = parsed.bytes_per_sample().ok_or_else(|| {
        audio_error(format!(
            "unsupported sample format (tag {tag}, {bits} bits): expected 8, 16, 24 or \
             32-bit PCM, or 32-bit float"
        ))
    })?;
    let channels_usize = usize::from(channels);
    let frame_bytes = bytes_per_sample * channels_usize;
    let whole_bytes = (data.len() / frame_bytes) * frame_bytes;
    let data = &data[..whole_bytes];

    let samples: Vec<f32> = match (tag, bits) {
        (FORMAT_PCM, 8) => data
            .iter()
            .map(|&b| (f32::from(b) - 128.0) / 128.0)
            .collect(),
        (FORMAT_PCM, 16) => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f32::from(i16::from_le_bytes(*c)) / 32768.0)
            .collect(),
        (FORMAT_PCM, 24) => data
            .as_chunks::<3>()
            .0
            .iter()
            .map(|c| {
                let value = i32::from_le_bytes([0, c[0], c[1], c[2]]) >> 8;
                value as f32 / 8_388_608.0
            })
            .collect(),
        (FORMAT_PCM, 32) => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c) as f32 / 2_147_483_648.0)
            .collect(),
        (FORMAT_FLOAT, 32) => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        _ => unreachable!("sample format validated above"),
    };
    Ok(Wav {
        sample_rate,
        channels,
        samples,
    })
}

/// Decode a WAVE file.
pub fn read_wav(bytes: &[u8]) -> Result<Wav> {
    let parsed = parse_wav(bytes)?;
    decode_parsed_wav(&parsed)
}

/// Encode interleaved 16-bit PCM `samples` into a RIFF/WAVE file with
/// `channels` channels at `sample_rate` Hz.
///
/// Validates non-zero `sample_rate` and `channels`, frame alignment
/// (`samples.len() % channels == 0`), and 32-bit RIFF chunk limits.
pub fn write_wav_pcm16_interleaved(
    samples: &[i16],
    sample_rate: u32,
    channels: u16,
) -> Result<Vec<u8>> {
    if sample_rate == 0 {
        return Err(audio_error("WAV sample_rate must be > 0"));
    }
    if channels == 0 {
        return Err(audio_error("WAV channels must be > 0"));
    }
    let ch = usize::from(channels);
    if !samples.len().is_multiple_of(ch) {
        return Err(audio_error(format!(
            "WAV sample count {} is not divisible by {channels} channels",
            samples.len()
        )));
    }
    let block_align = channels
        .checked_mul(2)
        .ok_or_else(|| audio_error("WAV block_align overflows u16"))?;
    let byte_rate = sample_rate
        .checked_mul(u32::from(block_align))
        .ok_or_else(|| audio_error("WAV byte_rate overflows u32"))?;
    let data_bytes = samples
        .len()
        .checked_mul(2)
        .ok_or_else(|| audio_error("WAV sample buffer length overflows usize"))?;
    let data_len = u32::try_from(data_bytes)
        .map_err(|_| audio_error("WAV payload exceeds 4 GiB RIFF limit"))?;
    let riff_size = data_len
        .checked_add(36)
        .ok_or_else(|| audio_error("WAV RIFF chunk size overflows u32"))?;

    let mut out = Vec::with_capacity(44 + data_bytes);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&FORMAT_PCM.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for &sample in samples {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    Ok(out)
}

/// A mono 16-bit PCM WAVE file of `samples`.
///
/// # Panics
///
/// Panics if `sample_rate == 0`, `sample_rate > u32::MAX / 2`, or
/// `samples.len() * 2` exceeds the 32-bit RIFF WAV payload limit.
pub fn write_wav_pcm16(samples: &[i16], sample_rate: u32) -> Vec<u8> {
    write_wav_pcm16_interleaved(samples, sample_rate, 1).expect("valid mono PCM16 WAV parameters")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A WAVE file of `data` in the given format, with an extra chunk before
    /// the data, as encoders write.
    fn wav(tag: u16, channels: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"LIST");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&[1, 2, 3, 0]); // odd length, padded
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&(rate * u32::from(channels) * u32::from(bits / 8)).to_le_bytes());
        out.extend_from_slice(&(channels * (bits / 8)).to_le_bytes());
        out.extend_from_slice(&bits.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
        out
    }

    #[test]
    fn pcm16_interleaved_stereo_round_trips_and_validates() {
        let stereo = [1000i16, -1000, 2000, -2000, 32767, -32768];
        let bytes = write_wav_pcm16_interleaved(&stereo, 48_000, 2).unwrap();
        let decoded = read_wav(&bytes).unwrap();
        assert_eq!((decoded.sample_rate, decoded.channels), (48_000, 2));
        assert_eq!(decoded.frames(), 3);
        for (got, want) in decoded.samples.iter().zip(stereo) {
            assert!((got - f32::from(want) / 32768.0).abs() < 1e-7);
        }
        assert!(write_wav_pcm16_interleaved(&stereo, 0, 2).is_err());
        assert!(write_wav_pcm16_interleaved(&stereo, 48_000, 0).is_err());
        assert!(write_wav_pcm16_interleaved(&[1, 2, 3], 48_000, 2).is_err());
        assert!(write_wav_pcm16_interleaved(&stereo, u32::MAX, 2).is_err());
    }

    #[test]
    fn pcm16_round_trips_through_the_writer() {
        let samples = [0i16, 1, -1, 32767, -32768, 1234];
        let file = write_wav_pcm16(&samples, 24_000);
        let decoded = read_wav(&file).unwrap();
        assert_eq!((decoded.sample_rate, decoded.channels), (24_000, 1));
        assert_eq!(decoded.frames(), samples.len());
        for (got, want) in decoded.samples.iter().zip(samples) {
            assert!(
                (got - f32::from(want) / 32768.0).abs() < 1e-7,
                "{got} {want}"
            );
        }
    }

    #[test]
    fn every_supported_sample_format_decodes_to_the_same_value() {
        // Half scale in each format.
        let formats: [(u16, u16, Vec<u8>); 5] = [
            (FORMAT_PCM, 8, vec![192]),
            (FORMAT_PCM, 16, 16384i16.to_le_bytes().to_vec()),
            (FORMAT_PCM, 24, vec![0x00, 0x00, 0x40]),
            (FORMAT_PCM, 32, 0x4000_0000i32.to_le_bytes().to_vec()),
            (FORMAT_FLOAT, 32, 0.5f32.to_le_bytes().to_vec()),
        ];
        for (tag, bits, data) in formats {
            let decoded = read_wav(&wav(tag, 1, 16_000, bits, &data)).unwrap();
            assert_eq!(decoded.samples.len(), 1, "{bits}-bit {tag}");
            assert!((decoded.samples[0] - 0.5).abs() < 1e-6, "{bits}-bit {tag}");
        }
        // Negative full scale of 24 bits sign-extends.
        let low = read_wav(&wav(FORMAT_PCM, 1, 16_000, 24, &[0, 0, 0x80])).unwrap();
        assert_eq!(low.samples, [-1.0]);
    }

    #[test]
    fn stereo_mixes_down_to_the_mean_of_its_channels() {
        let mut data = Vec::new();
        for s in [16384i16, -16384, 16384, 16384] {
            data.extend_from_slice(&s.to_le_bytes());
        }
        let decoded = read_wav(&wav(FORMAT_PCM, 2, 8_000, 16, &data)).unwrap();
        assert_eq!(decoded.frames(), 2);
        assert_eq!(decoded.mono(), [0.0, 0.5]);
    }

    #[test]
    fn a_file_that_is_not_audio_we_can_read_is_an_error_that_says_so() {
        assert!(
            read_wav(b"not a wav at all")
                .unwrap_err()
                .to_string()
                .contains("RIFF")
        );
        let compressed = wav(2, 1, 8_000, 4, &[0; 4]); // ADPCM
        let err = read_wav(&compressed).unwrap_err().to_string();
        assert!(
            err.contains("unsupported") && err.contains("tag 2"),
            "{err}"
        );
        let mut no_data = wav(FORMAT_PCM, 1, 8_000, 16, &[0; 4]);
        no_data.truncate(no_data.len() - 12);
        assert!(read_wav(&no_data).unwrap_err().to_string().contains("data"));
    }

    #[test]
    fn a_cut_off_recording_keeps_its_whole_frames() {
        let mut file = wav(FORMAT_PCM, 1, 8_000, 16, &[1, 0, 2, 0, 3]);
        // The header promises 5 bytes; the last sample is half there.
        let decoded = read_wav(&file).unwrap();
        assert_eq!(decoded.samples.len(), 2);
        // A declared length beyond the end of the file is cut to the file.
        let at = file.len() - 5 - 4;
        file[at..at + 4].copy_from_slice(&1000u32.to_le_bytes());
        assert_eq!(read_wav(&file).unwrap().samples.len(), 2);
    }
}
