//! Audio in the formats macOS reads, decoded by its AudioToolbox: WAVE,
//! AIFF, CAF, FLAC, MP3, AAC or ALAC in an M4A or MP4 file, and Opus in
//! Ogg, among others. WebM and Vorbis are not among them.

// AudioToolbox is a C API: every call below crosses it.
#![allow(unsafe_code)]

use super::wav::{Wav, read_wav};
use crate::error::{Result, VocoderError};
use objc2_audio_toolbox::{
    AudioFileClose, AudioFileID, AudioFileOpenWithCallbacks, AudioFileTypeID, ExtAudioFileDispose,
    ExtAudioFileGetProperty, ExtAudioFileRead, ExtAudioFileRef, ExtAudioFileSetProperty,
    ExtAudioFileWrapAudioFileID, kAudioFileAAC_ADTSType, kAudioFileMP3Type,
    kExtAudioFileProperty_ClientDataFormat, kExtAudioFileProperty_FileDataFormat,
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
/// [`read_wav`], anything else with AudioToolbox. Audio longer than
/// `max_seconds` is refused as it decodes, so a small compressed file can't
/// grow into more memory than the caller allows.
pub fn read_audio(bytes: &[u8], max_seconds: f64) -> Result<Wav> {
    if !max_seconds.is_finite() || max_seconds <= 0.0 {
        return Err(audio_error(format!(
            "invalid max_seconds ({max_seconds}); must be finite and positive"
        )));
    }
    let wav = if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        read_wav(bytes)?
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

unsafe extern "C-unwind" fn read_bytes(
    client: NonNull<c_void>,
    position: i64,
    request: u32,
    buffer: NonNull<c_void>,
    actual: NonNull<u32>,
) -> i32 {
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

fn decode(bytes: &[u8], max_seconds: f64) -> Result<Wav> {
    let source = Source { bytes };
    let file = open(&source)?;
    let mut ext: ExtAudioFileRef = std::ptr::null_mut();
    // SAFETY: `file` is open; `Reader<'_>` borrows `file` so it drops before it.
    check(
        unsafe { ExtAudioFileWrapAudioFileID(file.0, false, NonNull::from(&mut ext)) },
        "reading the audio",
    )?;
    if ext.is_null() {
        return Err(audio_error("AudioToolbox returned a null ExtAudioFileRef"));
    }
    let reader = Reader(ext, PhantomData);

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

    let max_frames = (max_seconds * rate).ceil() as usize;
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
        let expected_samples = (frames as usize) * (channels as usize);
        let reported_bytes = list.mBuffers[0].mDataByteSize as usize;
        let written_samples = expected_samples.min(reported_bytes / 4).min(block.len());
        samples.extend_from_slice(&block[..written_samples]);
        if samples.len() / channels as usize > max_frames {
            return Err(audio_error(format!(
                "the audio runs longer than {max_seconds:.0} s"
            )));
        }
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
}
