//! Neural audio codec decoders: discrete speech tokens to waveform.
//!
//! [`Qwen3TtsCodec`] is the decoder of the Qwen3-TTS 12 Hz speech tokenizer,
//! the stage that turns a Qwen3-TTS talker's codes into 24 kHz audio. It is
//! causal throughout, so [`Qwen3TtsCodecStream`] decodes speech while it is
//! still being generated, with the same samples as decoding it whole.
//!
//! ```no_run
//! use pmetal_runtime::compat::Array;
//! use pmetal_vocoder::codec::Qwen3TtsCodec;
//! # fn run(codes: &[Array]) -> pmetal_vocoder::Result<()> {
//! let codec = Qwen3TtsCodec::from_dir("Qwen3-TTS-12Hz-1.7B-CustomVoice/speech_tokenizer".as_ref())?;
//! let mut stream = codec.stream(1);
//! for frames in codes {
//!     // `frames` is [1, 16, n]; each piece of audio is [1, n * 1920] at 24 kHz.
//!     let audio = stream.push(frames)?;
//! }
//! # Ok(())
//! # }
//! ```

mod config;
mod layers;
mod model;

pub use config::Qwen3TtsCodecConfig;
pub use model::{Qwen3TtsCodec, Qwen3TtsCodecStream};
