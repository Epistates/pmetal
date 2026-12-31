//! StepAudio2 / CosyVoice3 HiFTNet vocoders:
//! - [`StepAudio2HiFTGenerator`] (`hift_original.pt`, non-streaming simplex default)
//! - [`CausalHiFTGenerator`] (`hift.pt`, causal streaming vocoder with [`CausalHiftCache`])
//!
//! Uses real DFT/IDFT matrix products for `n_fft = 16, hop_len = 4` (avoiding
//! complex MLX buffers) paired with the crate's fused Metal overlap-add kernel
//! [`crate::audio::istft_overlap_add`].

use std::collections::HashMap;
use std::path::Path;

use pmetal_runtime::compat::{Array, Dtype, nn, ops};

use crate::audio::{hann_window, istft_overlap_add};
use crate::checkpoint::load_torch;
use crate::error::{Result, VocoderError};

const N_FFT: i32 = 16;
const HOP_LEN: i32 = 4;
const N_FREQS: i32 = N_FFT / 2 + 1; // 9
const UPSAMPLE_RATES: [i32; 3] = [8, 5, 3];
const UPSAMPLE_KERNELS: [i32; 3] = [16, 11, 7];
const UPSAMPLE_SCALE: i32 = 8 * 5 * 3 * HOP_LEN; // 480
const RESBLOCK_KERNELS: [i32; 3] = [3, 7, 11];
const SRC_RESBLOCK_KERNELS: [i32; 3] = [7, 7, 11];
const DILATIONS: [i32; 3] = [1, 3, 5];
const AUDIO_LIMIT: f32 = 0.99;
const CONV_PRE_LOOK_RIGHT: i32 = 4;

mod layers;
#[cfg(test)]
mod tests;

pub use layers::reconstruct_weight_norm_trailing;
use layers::*;

/// Non-streaming `StepAudio2HiFTGenerator` loaded from `hift_original.pt`.
#[derive(Debug)]
pub struct StepAudio2HiFTGenerator {
    m_source: SourceModuleHnNsf,
    f0_predictor: F0Predictor,
    conv_pre: HiftConv1d,
    ups: [crate::nn::ConvTranspose1d; 3],
    source_downs: [HiftConv1d; 3],
    source_resblocks: [HiftResBlock; 3],
    resblocks: Vec<HiftResBlock>,
    conv_post: HiftConv1d,
    stft: SmallStft16,
}

impl StepAudio2HiFTGenerator {
    /// Load from `hift_original.pt`.
    pub fn load_pt(path: impl AsRef<Path>) -> Result<Self> {
        let mut map = load_hift_map(path.as_ref())?;
        let m_source = load_source_module(&mut map)?;
        let f0_predictor = load_f0_predictor(&mut map, false)?;
        let conv_pre = load_hift_conv1d(&mut map, "conv_pre", 1, 3, 1, 0, 0)?;

        let mut make_up = |idx: usize,
                           in_c: i32,
                           out_c: i32|
         -> Result<crate::nn::ConvTranspose1d> {
            let k = UPSAMPLE_KERNELS[idx];
            let s = UPSAMPLE_RATES[idx];
            let p = (k - s) / 2;
            let mut ct = crate::nn::ConvTranspose1d::new(in_c, out_c, k, s, p, true)?;
            let w = map
                .remove(&format!("ups.{idx}.weight"))
                .ok_or_else(|| VocoderError::WeightLoad(format!("HiFT missing ups.{idx}.weight")))?
                .transpose_axes(&[0, 2, 1]); // [in, out, k] -> [in, k, out]
            w.eval();
            let b = map
                .remove(&format!("ups.{idx}.bias"))
                .ok_or_else(|| VocoderError::WeightLoad(format!("HiFT missing ups.{idx}.bias")))?;
            b.eval();
            ct.weight.load(w, None);
            ct.bias = Some(b);
            Ok(ct)
        };
        let ups = [
            make_up(0, 512, 256)?,
            make_up(1, 256, 128)?,
            make_up(2, 128, 64)?,
        ];
        let source_downs = [
            load_hift_conv1d(&mut map, "source_downs.0", 15, 7, 1, 0, 0)?,
            load_hift_conv1d(&mut map, "source_downs.1", 3, 1, 1, 0, 0)?,
            load_hift_conv1d(&mut map, "source_downs.2", 1, 0, 1, 0, 0)?,
        ];
        let source_resblocks = [
            load_resblock(
                &mut map,
                "source_resblocks.0",
                SRC_RESBLOCK_KERNELS[0],
                false,
            )?,
            load_resblock(
                &mut map,
                "source_resblocks.1",
                SRC_RESBLOCK_KERNELS[1],
                false,
            )?,
            load_resblock(
                &mut map,
                "source_resblocks.2",
                SRC_RESBLOCK_KERNELS[2],
                false,
            )?,
        ];
        let mut resblocks = Vec::with_capacity(9);
        for i in 0..9 {
            resblocks.push(load_resblock(
                &mut map,
                &format!("resblocks.{i}"),
                RESBLOCK_KERNELS[i % 3],
                false,
            )?);
        }
        let conv_post = load_hift_conv1d(&mut map, "conv_post", 1, 3, 1, 0, 0)?;
        let stft = SmallStft16::new()?;
        Ok(Self {
            m_source,
            f0_predictor,
            conv_pre,
            ups,
            source_downs,
            source_resblocks,
            resblocks,
            conv_post,
            stft,
        })
    }

    /// Synthesize a 24 kHz mono waveform `[samples]` from mel `[1, 80, T]`.
    pub fn inference(&self, mel: &Array) -> Result<Vec<f32>> {
        let mel_f32 = mel.as_dtype(Dtype::Float32);
        let f0 = self.f0_predictor.forward(&mel_f32); // [1, T, 1]
        let f0_up = ops::repeat_axis(f0, UPSAMPLE_SCALE, 1); // [1, T*480, 1]
        let s = self.m_source.forward(&f0_up); // [1, 1, T*480]
        let s_stft = self.stft.stft(&s.squeeze_axes(&[1])); // [1, 18, F_s]

        let mut x = self.conv_pre.forward_nct(&mel_f32);
        for i in 0..3 {
            x = nn::leaky_relu(&x, 0.1);
            let x_ntc = self.ups[i].forward(&x.transpose_axes(&[0, 2, 1]))?;
            x = x_ntc.transpose_axes(&[0, 2, 1]);
            if i == 2 {
                let refl = ops::slice_axis(&x, 2, 1, 2);
                x = ops::concatenate_axis(&[&refl, &x], 2);
            }
            let si = self.source_downs[i].forward_nct(&s_stft);
            let si = self.source_resblocks[i].forward_nct(si);
            let target_len = x.dim(2).min(si.dim(2));
            x = ops::slice_axis(&x, 2, 0, target_len).add(&ops::slice_axis(&si, 2, 0, target_len));
            let base = i * 3;
            let r0 = self.resblocks[base].forward_nct(x.clone());
            let r1 = self.resblocks[base + 1].forward_nct(x.clone());
            let r2 = self.resblocks[base + 2].forward_nct(x);
            x = r0.add(&r1).add(&r2).multiply(&Array::from_f32(1.0 / 3.0));
        }
        x = nn::leaky_relu(&x, 0.01);
        x = self.conv_post.forward_nct(&x);
        let mag = ops::exp(&ops::slice_axis(&x, 1, 0, N_FREQS));
        let phase = ops::sin(&ops::slice_axis(&x, 1, N_FREQS, N_FFT + 2));
        let wav = ops::clip(
            &self.stft.istft(&mag, &phase)?,
            Some(&Array::from_f32(-AUDIO_LIMIT)),
            Some(&Array::from_f32(AUDIO_LIMIT)),
        );
        wav.eval();
        Ok(wav.as_slice::<f32>().to_vec())
    }
}

/// Streaming state carried between [`CausalHiFTGenerator::decode_streaming`] chunks.
#[derive(Debug, Default, Clone)]
pub struct CausalHiftCache {
    /// Last excitation samples `[1, 1, tail]` spliced into the next chunk.
    pub cache_source: Option<Array>,
    /// Trailing mel frames `[1, 80, CONV_PRE_LOOK_RIGHT]` kept for lookahead continuity.
    pub tail_mel: Option<Array>,
}

/// Streaming `CausalHiFTGenerator` loaded from `hift.pt`.
#[derive(Debug)]
pub struct CausalHiFTGenerator {
    m_source: SourceModuleHnNsf,
    f0_predictor: F0Predictor,
    conv_pre: HiftConv1d,
    ups: [(i32, HiftConv1d); 3],
    source_downs: [HiftConv1d; 3],
    source_resblocks: [HiftResBlock; 3],
    resblocks: Vec<HiftResBlock>,
    conv_post: HiftConv1d,
    stft: SmallStft16,
}

impl CausalHiFTGenerator {
    /// Load from `hift.pt` (`CausalConv1dUpsample` layout `[out, in, k]`).
    pub fn load_pt(path: impl AsRef<Path>) -> Result<Self> {
        let mut map = load_hift_map(path.as_ref())?;
        let m_source = load_source_module(&mut map)?;
        let f0_predictor = load_f0_predictor(&mut map, true)?;
        let conv_pre = load_hift_conv1d(&mut map, "conv_pre", 1, 0, 1, 0, CONV_PRE_LOOK_RIGHT)?;

        let ups = [
            (
                UPSAMPLE_RATES[0],
                load_hift_conv1d(&mut map, "ups.0", 1, 0, 1, UPSAMPLE_KERNELS[0] - 1, 0)?,
            ),
            (
                UPSAMPLE_RATES[1],
                load_hift_conv1d(&mut map, "ups.1", 1, 0, 1, UPSAMPLE_KERNELS[1] - 1, 0)?,
            ),
            (
                UPSAMPLE_RATES[2],
                load_hift_conv1d(&mut map, "ups.2", 1, 0, 1, UPSAMPLE_KERNELS[2] - 1, 0)?,
            ),
        ];
        // Causal left-padded source downsampling convs matching kernels 30/6/1, strides 15/3/1.
        let source_downs = [
            load_hift_conv1d(&mut map, "source_downs.0", 15, 0, 1, 15, 0)?,
            load_hift_conv1d(&mut map, "source_downs.1", 3, 0, 1, 3, 0)?,
            load_hift_conv1d(&mut map, "source_downs.2", 1, 0, 1, 0, 0)?,
        ];
        let source_resblocks = [
            load_resblock(
                &mut map,
                "source_resblocks.0",
                SRC_RESBLOCK_KERNELS[0],
                true,
            )?,
            load_resblock(
                &mut map,
                "source_resblocks.1",
                SRC_RESBLOCK_KERNELS[1],
                true,
            )?,
            load_resblock(
                &mut map,
                "source_resblocks.2",
                SRC_RESBLOCK_KERNELS[2],
                true,
            )?,
        ];
        let mut resblocks = Vec::with_capacity(9);
        for i in 0..9 {
            resblocks.push(load_resblock(
                &mut map,
                &format!("resblocks.{i}"),
                RESBLOCK_KERNELS[i % 3],
                true,
            )?);
        }
        let conv_post = load_hift_conv1d(&mut map, "conv_post", 1, 0, 1, 6, 0)?;
        let stft = SmallStft16::new()?;
        Ok(Self {
            m_source,
            f0_predictor,
            conv_pre,
            ups,
            source_downs,
            source_resblocks,
            resblocks,
            conv_post,
            stft,
        })
    }

    fn decode_inner(
        &self,
        mel_f32: &Array,
        cache_source: Option<&Array>,
    ) -> Result<(Array, Array)> {
        let f0 = self.f0_predictor.forward(mel_f32); // [1, T, 1]
        let f0_up = ops::repeat_axis(f0, UPSAMPLE_SCALE, 1);
        let mut s = self.m_source.forward(&f0_up); // [1, 1, T*480]
        if let Some(prev) = cache_source {
            let plen = prev.dim(2);
            if plen > 0 && plen < s.dim(2) {
                let tail = ops::slice_axis(&s, 2, plen, s.dim(2));
                s = ops::concatenate_axis(&[prev, &tail], 2);
            }
        }
        let s_stft = self.stft.stft(&s.squeeze_axes(&[1]));

        let mut x = self.conv_pre.forward_nct(mel_f32);
        for i in 0..3 {
            x = nn::leaky_relu(&x, 0.1);
            let (factor, ref conv) = self.ups[i];
            let up = ops::repeat_axis(x, factor, 2);
            x = conv.forward_nct(&up);

            let si = self.source_downs[i].forward_nct(&s_stft);
            let si = self.source_resblocks[i].forward_nct(si);
            let target_len = x.dim(2).min(si.dim(2));
            x = ops::slice_axis(&x, 2, 0, target_len).add(&ops::slice_axis(&si, 2, 0, target_len));
            let base = i * 3;
            let r0 = self.resblocks[base].forward_nct(x.clone());
            let r1 = self.resblocks[base + 1].forward_nct(x.clone());
            let r2 = self.resblocks[base + 2].forward_nct(x);
            x = r0.add(&r1).add(&r2).multiply(&Array::from_f32(1.0 / 3.0));
        }
        x = nn::leaky_relu(&x, 0.01);
        x = self.conv_post.forward_nct(&x);
        let mag = ops::exp(&ops::slice_axis(&x, 1, 0, N_FREQS));
        let phase = ops::sin(&ops::slice_axis(&x, 1, N_FREQS, N_FFT + 2));
        let wav = ops::clip(
            &self.stft.istft(&mag, &phase)?,
            Some(&Array::from_f32(-AUDIO_LIMIT)),
            Some(&Array::from_f32(AUDIO_LIMIT)),
        );
        Ok((wav, s))
    }

    /// Synthesize a full 24 kHz mono waveform `[samples]` from mel `[1, 80, T]`.
    pub fn inference(&self, mel: &Array) -> Result<Vec<f32>> {
        let (wav, _) = self.decode_inner(&mel.as_dtype(Dtype::Float32), None)?;
        wav.eval();
        Ok(wav.as_slice::<f32>().to_vec())
    }

    /// Streaming causal synthesis with lookahead tail caching across chunks.
    pub fn decode_streaming(
        &self,
        mel_chunk: &Array,
        cache: &mut CausalHiftCache,
        finalize: bool,
    ) -> Result<Vec<f32>> {
        let mel_f32 = mel_chunk.as_dtype(Dtype::Float32);
        let input = match &cache.tail_mel {
            Some(prev) => ops::concatenate_axis(&[prev, &mel_f32], 2),
            None => mel_f32,
        };
        let keep_prefix = cache.tail_mel.as_ref().map_or(0, |p| p.dim(2) as usize);
        let total_frames = input.dim(2) as usize;
        let (wav, s) = self.decode_inner(&input, cache.cache_source.as_ref())?;
        wav.eval();
        s.eval();

        let total_samples = wav.dim(1) as usize;
        let start_sample = (keep_prefix * UPSAMPLE_SCALE as usize).min(total_samples);
        let end_sample = if finalize {
            total_samples
        } else {
            let look = (CONV_PRE_LOOK_RIGHT as usize) * UPSAMPLE_SCALE as usize;
            total_samples.saturating_sub(look).max(start_sample)
        };
        if !finalize && total_frames > CONV_PRE_LOOK_RIGHT as usize {
            let start_f = (total_frames - CONV_PRE_LOOK_RIGHT as usize) as i32;
            let tail = ops::slice_axis(&input, 2, start_f, total_frames as i32);
            tail.eval();
            cache.tail_mel = Some(tail);
            let s_len = s.dim(2) as usize;
            let s_keep = (CONV_PRE_LOOK_RIGHT as usize) * UPSAMPLE_SCALE as usize;
            if s_len >= s_keep {
                let sc = ops::slice_axis(&s, 2, (s_len - s_keep) as i32, s_len as i32);
                sc.eval();
                cache.cache_source = Some(sc);
            }
        } else if finalize {
            cache.tail_mel = None;
            cache.cache_source = None;
        }
        Ok(wav.as_slice::<f32>()[start_sample..end_sample].to_vec())
    }
}
