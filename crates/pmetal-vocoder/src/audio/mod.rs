//! Audio front end for the vocoder.
//!
//! MLX-native implementations of:
//! - the STFT and its inverse, matching `torch.stft` / `torch.istft`
//! - the librosa-compatible mel filterbank
//! - the BigVGAN mel front end ([`MelFrontEnd`])
//! - windowed-sinc sample-rate conversion ([`Resampler`])
//! - the constant-Q transform (when the `train` feature is enabled)
//! - RIFF/WAVE reading and writing ([`read_wav`], [`write_wav_pcm16`]), and
//!   reading the other formats macOS decodes ([`read_audio`])

#[cfg(feature = "train")]
mod cqt;
#[cfg(feature = "train")]
mod cqt_basis;
mod decode;
mod mel;
pub mod mel_filterbank;
mod pcm;
mod resample;
mod resample_kernel;
mod stft;
mod wav;

#[cfg(feature = "train")]
pub use cqt::*;
pub use decode::*;
pub use mel::*;
pub use pcm::*;
pub use resample::*;
pub use stft::*;
pub use wav::*;
