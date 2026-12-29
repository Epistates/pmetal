//! Audio in the formats macOS reads, decoded by its AudioToolbox: WAVE,
//! AIFF, CAF, FLAC, MP3, AAC or ALAC in an M4A or MP4 file, and Opus in
//! Ogg, among others. WebM and Vorbis are not among them.

// AudioToolbox is a C API: every call below crosses it.
#![allow(unsafe_code)]

use super::wav::{Wav, decode_parsed_wav, parse_wav};
use crate::error::{Result, VocoderError};
use objc2_audio_toolbox::{
    AudioFileClose, AudioFileID, AudioFileOpenWithCallbacks, AudioFileTypeID, ExtAudioFileDispose,
    ExtAudioFileGetProperty, ExtAudioFileRead, ExtAudioFileRef, ExtAudioFileSetProperty,
    ExtAudioFileWrapAudioFileID, kAudioFileAAC_ADTSType, kAudioFileMP3Type,
    kAudioFilePositionError, kExtAudioFileProperty_ClientDataFormat,
    kExtAudioFileProperty_FileDataFormat,
};
use objc2_core_audio_types::{
    AudioBuffer, AudioBufferList, AudioStreamBasicDescription, kAudioFormatFlagIsFloat,
    kAudioFormatFlagIsPacked, kAudioFormatLinearPCM,
};
use std::ffi::c_void;
use std::marker::PhantomData;
use std::ptr::NonNull;

/// Frames decoded at a time.
const BLOCK_FRAMES: u32 = 8192;
/// Maximum audio channels accepted from untrusted headers (prevents u32 overflow
/// and multi-GB heap allocations in `ExtAudioFileRead`).
const MAX_CHANNELS: u32 = 64;

fn audio_error(message: impl Into<String>) -> VocoderError {
    VocoderError::Audio(message.into())
}

/// Decode `bytes`, a file in any format macOS reads, into interleaved float
/// samples at the file's own rate and channel count: a WAVE file with
/// [`super::wav::read_wav`], anything else with AudioToolbox. Audio longer than
/// `max_seconds` is refused as it decodes, so a small compressed file can't
/// grow into more memory than the caller allows.
pub fn read_audio(bytes: &[u8], max_seconds: f64) -> Result<Wav> {
    if !max_seconds.is_finite() || max_seconds <= 0.0 {
        return Err(audio_error(format!(
            "invalid max_seconds ({max_seconds}); must be finite and positive"
        )));
    }
    let wav = if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        let parsed = parse_wav(bytes)?;
        if parsed.bytes_per_sample().is_some() {
            if let Some(frames) = parsed.frames() {
                let seconds = frames as f64 / f64::from(parsed.sample_rate.max(1));
                if seconds > max_seconds {
                    return Err(audio_error(format!(
                        "the audio runs longer than {max_seconds:.0} s"
                    )));
                }
            }
            decode_parsed_wav(&parsed)?
        } else {
            // Non-PCM / compressed WAV (e.g. ADPCM, mu-law, A-law): fall back to AudioToolbox.
            decode(bytes, max_seconds)?
        }
    } else {
        decode(bytes, max_seconds)?
    };
    let seconds = wav.frames() as f64 / f64::from(wav.sample_rate.max(1));
    if seconds > max_seconds {
        return Err(audio_error(format!(
            "the audio runs longer than {max_seconds:.0} s"
        )));
    }
    Ok(wav)
}

/// The file's bytes, as AudioToolbox reads them through its callbacks.
struct Source<'a> {
    bytes: &'a [u8],
}

// `objc2-audio-toolbox` defines `AudioFile_ReadProc` / `AudioFile_GetSizeProc` as
// `extern "C-unwind"`; both callbacks below are strictly panic-free and never unwind.
unsafe extern "C-unwind" fn read_bytes(
    client: NonNull<c_void>,
    position: i64,
    request: u32,
    buffer: NonNull<c_void>,
    actual: NonNull<u32>,
) -> i32 {
    if position < 0 {
        // SAFETY: AudioToolbox supplies a valid `actual` out-pointer.
        unsafe { actual.write(0) };
        return kAudioFilePositionError;
    }
    // SAFETY: `client` is the `Source` `decode` passed, alive for the call.
    let source = unsafe { client.cast::<Source<'_>>().as_ref() };
    let start = usize::try_from(position)
        .unwrap_or(usize::MAX)
        .min(source.bytes.len());
    let count = (request as usize).min(source.bytes.len() - start);
    // SAFETY: AudioToolbox gives a buffer of `request` bytes; `count` is no more.
    unsafe {
        std::ptr::copy_nonoverlapping(
            source.bytes.as_ptr().add(start),
            buffer.cast::<u8>().as_ptr(),
            count,
        );
        actual.write(count as u32);
    }
    0
}

unsafe extern "C-unwind" fn byte_count(client: NonNull<c_void>) -> i64 {
    // SAFETY: as in `read_bytes`.
    let source = unsafe { client.cast::<Source<'_>>().as_ref() };
    source.bytes.len() as i64
}

/// An open AudioFile, closed when dropped. Lifetime `'a` binds it to the
/// `Source` passed to `AudioFileOpenWithCallbacks`.
struct File<'a>(AudioFileID, PhantomData<&'a Source<'a>>);

impl<'a> File<'a> {
    /// Wrap this open `AudioFileID` in an `ExtAudioFile` whose lifetime is bound
    /// to `&'a self`, guaranteeing the reader drops before the underlying file.
    fn wrap(&'a self) -> Result<Reader<'a>> {
        let mut ext: ExtAudioFileRef = std::ptr::null_mut();
        // SAFETY: `self.0` is open and outlives `Reader<'a>` by lifetime `'a`.
        check(
            unsafe { ExtAudioFileWrapAudioFileID(self.0, false, NonNull::from(&mut ext)) },
            "reading the audio",
        )?;
        if ext.is_null() {
            return Err(audio_error("AudioToolbox returned a null ExtAudioFileRef"));
        }
        Ok(Reader(ext, PhantomData))
    }
}

impl Drop for File<'_> {
    fn drop(&mut self) {
        // SAFETY: opened by `AudioFileOpenWithCallbacks`, closed once.
        unsafe { AudioFileClose(self.0) };
    }
}

/// An ExtAudioFile over a `File`, disposed when dropped (before the file).
struct Reader<'a>(ExtAudioFileRef, PhantomData<&'a File<'a>>);

impl Drop for Reader<'_> {
    fn drop(&mut self) {
        // SAFETY: made by `ExtAudioFileWrapAudioFileID`, disposed once.
        unsafe { ExtAudioFileDispose(self.0) };
    }
}

/// An AudioToolbox status as an error: most are four-character codes
/// (`typ?`, `fmt?`).
fn status_error(status: i32, what: &str) -> VocoderError {
    let code = status.to_be_bytes();
    let shown = if code.iter().all(|b| b.is_ascii_graphic()) {
        format!("'{}'", String::from_utf8_lossy(&code))
    } else {
        status.to_string()
    };
    audio_error(format!("{what}: AudioToolbox status {shown}"))
}

fn check(status: i32, what: &str) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(status_error(status, what))
    }
}

fn open<'a>(source: &'a Source<'a>) -> Result<File<'a>> {
    // Most formats announce themselves; a bare MP3 or ADTS stream may need
    // its type named.
    let hints: [AudioFileTypeID; 3] = [0, kAudioFileMP3Type, kAudioFileAAC_ADTSType];
    let mut last = 0;
    for hint in hints {
        let mut id: AudioFileID = std::ptr::null_mut();
        // SAFETY: `source` outlives `File<'a>` by lifetime `'a`;
        // the callbacks read it only.
        let status = unsafe {
            AudioFileOpenWithCallbacks(
                NonNull::from(source).cast(),
                Some(read_bytes),
                None,
                Some(byte_count),
                None,
                hint,
                NonNull::from(&mut id),
            )
        };
        if status == 0 && !id.is_null() {
            return Ok(File(id, PhantomData));
        }
        last = status;
    }
    Err(status_error(last, "not an audio file macOS reads"))
}

fn max_frames_for(max_seconds: f64, rate: f64) -> Result<usize> {
    let raw = (max_seconds * rate).ceil();
    if !raw.is_finite() || raw < 0.0 || raw >= usize::MAX as f64 {
        return Err(audio_error(format!(
            "max_seconds ({max_seconds}) overflows frame count at {rate} Hz"
        )));
    }
    Ok(raw as usize)
}

fn decode(bytes: &[u8], max_seconds: f64) -> Result<Wav> {
    let source = Source { bytes };
    let file = open(&source)?;
    let reader = file.wrap()?;

    let mut format = AudioStreamBasicDescription {
        mSampleRate: 0.0,
        mFormatID: 0,
        mFormatFlags: 0,
        mBytesPerPacket: 0,
        mFramesPerPacket: 0,
        mBytesPerFrame: 0,
        mChannelsPerFrame: 0,
        mBitsPerChannel: 0,
        mReserved: 0,
    };
    let mut size = size_of::<AudioStreamBasicDescription>() as u32;
    // SAFETY: `format` is an ASBD of `size` bytes.
    check(
        unsafe {
            ExtAudioFileGetProperty(
                reader.0,
                kExtAudioFileProperty_FileDataFormat,
                NonNull::from(&mut size),
                NonNull::from(&mut format).cast(),
            )
        },
        "reading the audio's format",
    )?;
    let channels = format.mChannelsPerFrame;
    let rate = format.mSampleRate;
    if channels == 0 || channels > MAX_CHANNELS || !(1.0..=1_000_000.0).contains(&rate) {
        return Err(audio_error(format!(
            "the audio claims {channels} channels at {rate} Hz"
        )));
    }

    let bytes_per_frame = channels
        .checked_mul(4)
        .ok_or_else(|| audio_error("audio frame byte size overflow"))?;
    let block_samples = (BLOCK_FRAMES as usize)
        .checked_mul(channels as usize)
        .ok_or_else(|| audio_error("audio decode block size overflow"))?;
    let block_bytes_u32 = block_samples
        .checked_mul(4)
        .and_then(|b| u32::try_from(b).ok())
        .ok_or_else(|| audio_error("audio decode buffer byte size overflow"))?;

    // Read it as interleaved 32-bit float at its own rate and channels.
    let client = AudioStreamBasicDescription {
        mSampleRate: rate,
        mFormatID: kAudioFormatLinearPCM,
        mFormatFlags: kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked,
        mBytesPerPacket: bytes_per_frame,
        mFramesPerPacket: 1,
        mBytesPerFrame: bytes_per_frame,
        mChannelsPerFrame: channels,
        mBitsPerChannel: 32,
        mReserved: 0,
    };
    // SAFETY: `client` is an ASBD of the size given.
    check(
        unsafe {
            ExtAudioFileSetProperty(
                reader.0,
                kExtAudioFileProperty_ClientDataFormat,
                size_of::<AudioStreamBasicDescription>() as u32,
                NonNull::from(&client).cast(),
            )
        },
        "decoding the audio to float samples",
    )?;

    let max_frames = max_frames_for(max_seconds, rate)?;
    let channels_usize = channels as usize;
    let mut samples = Vec::new();
    let mut block = vec![0f32; block_samples];
    loop {
        let mut frames = BLOCK_FRAMES;
        let mut list = AudioBufferList {
            mNumberBuffers: 1,
            mBuffers: [AudioBuffer {
                mNumberChannels: channels,
                mDataByteSize: block_bytes_u32,
                mData: block.as_mut_ptr().cast(),
            }],
        };
        // SAFETY: `list` describes `block`, which holds `BLOCK_FRAMES` frames.
        check(
            unsafe {
                ExtAudioFileRead(
                    reader.0,
                    NonNull::from(&mut frames),
                    NonNull::from(&mut list),
                )
            },
            "decoding the audio",
        )?;
        if frames == 0 {
            break;
        }
        if frames > BLOCK_FRAMES {
            return Err(audio_error(format!(
                "AudioToolbox returned {frames} frames exceeding buffer capacity {BLOCK_FRAMES}"
            )));
        }
        let expected_samples = (frames as usize) * channels_usize;
        let reported_bytes = list.mBuffers[0].mDataByteSize as usize;
        let written_samples = expected_samples.min(reported_bytes / 4).min(block.len());
        let aligned_samples = written_samples - (written_samples % channels_usize);
        if aligned_samples == 0 {
            return Err(audio_error(
                "AudioToolbox returned a partial or empty audio frame",
            ));
        }
        let current_frames = samples.len() / channels_usize;
        let new_frames = aligned_samples / channels_usize;
        if current_frames.saturating_add(new_frames) > max_frames {
            return Err(audio_error(format!(
                "the audio runs longer than {max_seconds:.0} s"
            )));
        }
        samples.extend_from_slice(&block[..aligned_samples]);
    }
    drop(reader);
    drop(file);
    if samples.is_empty() {
        return Err(audio_error("the audio holds no samples"));
    }
    Ok(Wav {
        sample_rate: rate.round() as u32,
        channels: u16::try_from(channels)
            .map_err(|_| audio_error(format!("the audio has {channels} channels")))?,
        samples,
    })
}

#[cfg(test)]
mod security_tests {
    use super::*;

    #[test]
    fn read_audio_rejects_non_finite_or_non_positive_max_seconds() {
        assert!(read_audio(b"RIFF0000WAVE", f64::NAN).is_err());
        assert!(read_audio(b"RIFF0000WAVE", f64::INFINITY).is_err());
        assert!(read_audio(b"RIFF0000WAVE", 0.0).is_err());
        assert!(read_audio(b"RIFF0000WAVE", -5.0).is_err());
    }

    #[test]
    fn read_audio_refuses_oversized_wav_from_header_before_decode() {
        // Construct a 1-second 2-channel 16-bit PCM WAV (unsupported-format error
        // would fire in read_wav if header duration weren't checked first; verify
        // valid oversized WAV returns duration error immediately).
        let rate = 8_000u32;
        let channels = 2u16;
        let data = vec![0u8; (rate as usize) * usize::from(channels) * 2];
        let mut wav = Vec::with_capacity(44 + data.len());
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36u32 + data.len() as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&channels.to_le_bytes());
        wav.extend_from_slice(&rate.to_le_bytes());
        wav.extend_from_slice(&(rate * u32::from(channels) * 2).to_le_bytes());
        wav.extend_from_slice(&(channels * 2).to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
        wav.extend_from_slice(&data);

        let err = read_audio(&wav, 0.1).unwrap_err().to_string();
        assert!(err.contains("longer than"), "{err}");
        assert!(read_audio(&wav, 1.5).is_ok());
    }

    #[test]
    fn read_bytes_returns_position_error_on_negative_seek() {
        let source = Source { bytes: b"abcdef" };
        let mut buf = [0u8; 4];
        let mut actual = 99u32;
        // SAFETY: all pointers refer to live stack variables matching their types.
        let status = unsafe {
            read_bytes(
                NonNull::from(&source).cast(),
                -1,
                buf.len() as u32,
                NonNull::from(&mut buf).cast(),
                NonNull::from(&mut actual),
            )
        };
        assert_eq!(status, kAudioFilePositionError);
        assert_eq!(status, -40);
        assert_eq!(actual, 0);
    }

    #[test]
    fn max_frames_for_guards_overflow() {
        assert!(max_frames_for(f64::MAX, 48_000.0).is_err());
        assert!(max_frames_for(1e20, 48_000.0).is_err());
        assert_eq!(max_frames_for(1.25, 16_000.0).unwrap(), 20_000);
    }

    #[test]
    fn non_pcm_wav_falls_back_to_audiotoolbox() {
        // Tag 2 (MS-ADPCM) is rejected by read_wav, so read_audio must route it
        // to AudioToolbox rather than returning read_wav's "unsupported sample format".
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&40u32.to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes()); // ADPCM
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&8_000u32.to_le_bytes());
        wav.extend_from_slice(&4_000u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&4u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&4u32.to_le_bytes());
        wav.extend_from_slice(&[0u8; 4]);
        let err = read_audio(&wav, 10.0).unwrap_err().to_string();
        assert!(
            err.contains("AudioToolbox"),
            "expected AudioToolbox fallback error, got: {err}"
        );
    }
}
