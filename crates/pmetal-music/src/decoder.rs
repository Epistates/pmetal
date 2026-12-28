//! 48 kHz stereo spectral audio decoder (`decoder/`).
//!
//! Translates 25 Hz DiT audio latents `[T, 128]` into 48 kHz stereo PCM audio
//! (`1920` samples per latent frame):
//! - 1D residual bottleneck (`128 -> 8192 -> 8192`) reshaped to `[B, T, 8, 1024]`.
//! - `pre_split_block` followed by L/R channel split `[2*B, T, 8, 512]`.
//! - 7 `decoder_stream` blocks with strides `[(2,2),(2,2),(1,2),(1,2),(1,4),(1,2),(1,2)]`
//!   using exact polyphase `conv2d` + Metal `interleave_frequency_phases` and
//!   per-frequency Metal `snake_per_frequency` activations.
//! - `output_conv` `[B, 4T, 2048, 2]` -> complex STFT with zero Nyquist bin ->
//!   `irfft(4096)` -> centered Hann-window overlap-add (`hop = 480`) via Metal
//!   `decoder_istft_overlap_add`, chunked at `128` frames / `32` overlap.

use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;

use pmetal_runtime::compat::{Array, Dtype, fft, ops};
use pmetal_runtime::inline_array::try_load_safetensors_shard;
use pmetal_runtime::{MetalKernel, TemplateArg};
use pmetal_vocoder::audio::istft_overlap_add;

use crate::config::AudioDecoderConfig;
use crate::error::{MusicError, Result};

const STREAM_STRIDES: [(i32, i32); 7] = [(2, 2), (2, 2), (1, 2), (1, 2), (1, 4), (1, 2), (1, 2)];

const SNAKE_KERNEL_SRC: &str = r#"
uint idx = thread_position_in_grid.x;
uint total = x_shape[0] * x_shape[1] * x_shape[2] * x_shape[3];
if (idx >= total) return;
uint f = (idx / x_shape[3]) % x_shape[2];
float xv = static_cast<float>(x[idx]);
float a = static_cast<float>(alpha[f]);
float ib = static_cast<float>(inv_beta[f]);
float s = metal::precise::sin(xv * a);
out[idx] = static_cast<T>(xv + s * s * ib);
"#;

const INTERLEAVE_KERNEL_SRC: &str = r#"
// Inputs: stacked phases in shape [B, T_in, F_in, S_t * S_f * C_out]
// where flattened phase index p = ph_t * S_f + ph_f.
// Output shape: [B, T_in * S_t, F_in * S_f, C_out].
uint idx = thread_position_in_grid.x;
uint B = inp_shape[0];
uint T_in = inp_shape[1];
uint F_in = inp_shape[2];
uint P = inp_shape[3];
uint C_out = P / (uint(ST) * uint(SF));
uint T_out = T_in * uint(ST);
uint F_out = F_in * uint(SF);
uint total = B * T_out * F_out * C_out;
if (idx >= total) return;
uint c = idx % C_out;
uint rem = idx / C_out;
uint f_out = rem % F_out;
rem /= F_out;
uint t_out = rem % T_out;
uint b = rem / T_out;

uint t_in = t_out / uint(ST);
uint ph_t = t_out % uint(ST);
uint f_in = f_out / uint(SF);
uint ph_f = f_out % uint(SF);
uint src_c = (ph_t * uint(SF) + ph_f) * C_out + c;
uint src_idx = (((b * T_in + t_in) * F_in + f_in) * P) + src_c;
out[idx] = inp[src_idx];
"#;

fn interleave_kernel() -> Result<&'static MetalKernel> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    if let Some(k) = K.get() {
        return Ok(k);
    }
    let created = MetalKernel::new(
        "ace_music_interleave_frequency_phases_v1",
        &["inp"],
        &["out"],
        INTERLEAVE_KERNEL_SRC,
        "",
    )?;
    Ok(K.get_or_init(|| created))
}

fn snake_kernel() -> Result<&'static MetalKernel> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    if let Some(k) = K.get() {
        return Ok(k);
    }
    let created = MetalKernel::new(
        "ace_music_snake_per_frequency_v1",
        &["x", "alpha", "inv_beta"],
        &["out"],
        SNAKE_KERNEL_SRC,
        "",
    )?;
    Ok(K.get_or_init(|| created))
}

struct Bottleneck1d {
    alpha1: Array,
    inv_beta1: Array,
    conv1_w_t: Array,
    conv1_b: Array,
    alpha2: Array,
    inv_beta2: Array,
    conv2_w_t: Array,
    conv2_b: Array,
    shortcut_w_t: Array,
    shortcut_b: Array,
}

impl Bottleneck1d {
    fn load(weights: &mut HashMap<String, Array>, fp16: bool) -> Result<Self> {
        let cast = |a: Array| cast_decoder_weight(a, fp16);
        let take = |w: &mut HashMap<String, Array>, k: &str| -> Result<Array> {
            w.remove(k)
                .ok_or_else(|| MusicError::Decoder(format!("missing decoder weight `{k}`")))
        };
        Ok(Self {
            alpha1: cast(take(weights, "bottleneck_block.act.alpha")?)?,
            inv_beta1: cast(take(weights, "bottleneck_block.act.inverse_beta")?)?,
            conv1_w_t: cast(take(weights, "bottleneck_block.conv1.weight")?)?
                .transpose_axes(&[1, 0]),
            conv1_b: cast(take(weights, "bottleneck_block.conv1.bias")?)?,
            alpha2: cast(take(weights, "bottleneck_block.act2.alpha")?)?,
            inv_beta2: cast(take(weights, "bottleneck_block.act2.inverse_beta")?)?,
            conv2_w_t: cast(take(weights, "bottleneck_block.conv2.weight")?)?
                .transpose_axes(&[1, 0]),
            conv2_b: cast(take(weights, "bottleneck_block.conv2.bias")?)?,
            shortcut_w_t: cast(take(weights, "bottleneck_block.shortcut.weight")?)?
                .transpose_axes(&[1, 0]),
            shortcut_b: cast(take(weights, "bottleneck_block.shortcut.bias")?)?,
        })
    }

    fn forward(&self, x: &Array) -> Array {
        let shortcut = x.matmul(&self.shortcut_w_t).add(&self.shortcut_b);
        let h = snake_1d(x, &self.alpha1, &self.inv_beta1);
        let h = h.matmul(&self.conv1_w_t).add(&self.conv1_b);
        let h = snake_1d(&h, &self.alpha2, &self.inv_beta2);
        let h = h.matmul(&self.conv2_w_t).add(&self.conv2_b);
        h.add(&shortcut)
    }
}

/// Phase group for a 2D transposed convolution rewritten as polyphase `conv2d`.
struct PhaseGroup {
    /// Asymmetric input padding `[pad_t_left, pad_t_right, pad_f_left, pad_f_right]`.
    pad: [i32; 4],
    /// Stacked phase filter weights `[num_phases * C_out, k_eff_t, k_eff_f, C_in]`.
    weight: Array,
    /// Stacked biases `[num_phases * C_out]`.
    bias: Array,
    /// Output phase slot `(ph_t, ph_f)` -> flattened index `ph_t * s_f + ph_f`.
    phase_slots: Vec<usize>,
}

struct TransposedConv2dPhases {
    s_t: i32,
    s_f: i32,
    c_out: i32,
    groups: Vec<PhaseGroup>,
}

impl TransposedConv2dPhases {
    /// Decompose `ConvTranspose2d` weight `[C_out, K_T, K_F, C_in]` + `bias [C_out]`
    /// with stride `(s_t, s_f)` and symmetric cropping `((K_T - s_t)/2, (K_F - s_f)/2)`
    /// into exact polyphase `conv2d` groups.
    fn from_weight(weight: Array, bias: Array, stride: (i32, i32)) -> Result<Self> {
        let c_out = weight.dim(0);
        let k_t = weight.dim(1);
        let k_f = weight.dim(2);
        let c_in = weight.dim(3);
        let (s_t, s_f) = stride;

        let t_phases = decompose_axis_phases(k_t, s_t);
        let f_phases = decompose_axis_phases(k_f, s_f);

        // Group output phases that share the same input spatial padding window
        // so one `conv2d` computes all compatible phases together.
        type GroupedPhaseConv = Vec<([i32; 4], Vec<(usize, Array, Array)>)>;
        let mut grouped: GroupedPhaseConv = Vec::new();
        for (ph_t, (pad_tl, pad_tr, kt_indices)) in t_phases.iter().enumerate() {
            for (ph_f, (pad_fl, pad_fr, kf_indices)) in f_phases.iter().enumerate() {
                let pad = [*pad_tl, *pad_tr, *pad_fl, *pad_fr];
                let slot = ph_t * (s_f as usize) + ph_f;
                let sub_w = extract_subkernel(&weight, c_out, kt_indices, kf_indices, c_in);
                let slot_bias = bias.clone();
                if let Some((_, list)) = grouped.iter_mut().find(|(p, _)| *p == pad) {
                    list.push((slot, sub_w, slot_bias));
                } else {
                    grouped.push((pad, vec![(slot, sub_w, slot_bias)]));
                }
            }
        }

        let mut groups = Vec::with_capacity(grouped.len());
        for (pad, items) in grouped {
            let ws: Vec<Array> = items.iter().map(|(_, w, _)| w.clone()).collect();
            let bs: Vec<Array> = items.iter().map(|(_, _, b)| b.clone()).collect();
            let w_refs: Vec<&Array> = ws.iter().collect();
            let b_refs: Vec<&Array> = bs.iter().collect();
            let phase_slots = items.into_iter().map(|(s, _, _)| s).collect();
            groups.push(PhaseGroup {
                pad,
                weight: ops::concatenate_axis(&w_refs, 0),
                bias: ops::concatenate_axis(&b_refs, 0),
                phase_slots,
            });
        }

        Ok(Self {
            s_t,
            s_f,
            c_out,
            groups,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let b = x.dim(0);
        let t_in = x.dim(1);
        let f_in = x.dim(2);
        let n_phases = (self.s_t * self.s_f) as usize;
        let mut by_slot: Vec<Option<Array>> = vec![None; n_phases];

        for group in &self.groups {
            let [pt_l, pt_r, pf_l, pf_r] = group.pad;
            let x_padded = if pt_l == 0 && pt_r == 0 && pf_l == 0 && pf_r == 0 {
                x.clone()
            } else {
                ops::pad(
                    x,
                    &[(0, 0), (pt_l, pt_r), (pf_l, pf_r), (0, 0)],
                    None,
                    Some(0.0),
                )
            };
            let conv_out = x_padded
                .conv2d(&group.weight, 1, 1, 0, 0, 1, 1, 1)
                .add(&group.bias.reshape(&[1, 1, 1, -1]));

            if group.phase_slots.len() == 1 {
                by_slot[group.phase_slots[0]] = Some(conv_out);
            } else {
                let mut parts = ops::split(&conv_out, group.phase_slots.len() as i32, -1);
                for (&slot, part) in group.phase_slots.iter().zip(parts.drain(..)) {
                    by_slot[slot] = Some(part);
                }
            }
        }

        let ordered: Vec<Array> = by_slot
            .into_iter()
            .map(|o| o.expect("every phase slot populated"))
            .collect();
        if self.s_t == 1 && self.s_f == 1 {
            return Ok(ordered.into_iter().next().expect("1 phase"));
        }

        let refs: Vec<&Array> = ordered.iter().collect();
        let stacked = ops::concatenate_axis(&refs, -1);
        interleave_frequency_phases(&stacked, b, t_in, f_in, self.s_t, self.s_f, self.c_out)
    }
}

struct DecoderBlock2d {
    stride: (i32, i32),
    alpha: Array,
    inv_beta: Array,
    conv1_w: Array,
    conv1_b: Array,
    tconv: TransposedConv2dPhases,
    proj_w: Array,
    proj_b: Array,
}

impl DecoderBlock2d {
    fn load(
        prefix: &str,
        stride: (i32, i32),
        weights: &mut HashMap<String, Array>,
        fp16: bool,
    ) -> Result<Self> {
        let take = |w: &mut HashMap<String, Array>, field: &str| -> Result<Array> {
            let key = format!("{prefix}.{field}");
            w.remove(&key)
                .ok_or_else(|| MusicError::Decoder(format!("missing decoder weight `{key}`")))
        };
        let cast = |a: Array| cast_decoder_weight(a, fp16);

        let alpha = cast(take(weights, "act.alpha")?)?;
        let inv_beta = cast(take(weights, "act.inverse_beta")?)?;
        let conv1_w = cast(take(weights, "conv1.weight")?)?;
        let conv1_b = cast(take(weights, "conv1.bias")?)?;
        let tconv_w = cast(take(weights, "transposed_conv.weight")?)?;
        let tconv_b = cast(take(weights, "transposed_conv.bias")?)?;
        let proj_w = cast(take(weights, "projection.weight")?)?.transpose_axes(&[1, 0]);
        let proj_b = cast(take(weights, "projection.bias")?)?;

        let tconv = TransposedConv2dPhases::from_weight(tconv_w, tconv_b, stride)?;
        Ok(Self {
            stride,
            alpha,
            inv_beta,
            conv1_w,
            conv1_b,
            tconv,
            proj_w,
            proj_b,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let mut shortcut = x.matmul(&self.proj_w).add(&self.proj_b);
        if self.stride != (1, 1) {
            shortcut = nearest_upsample_2d(&shortcut, self.stride.0, self.stride.1);
        }

        let h = snake_2d_per_freq(x, &self.alpha, &self.inv_beta)?;
        let h = h
            .conv2d(&self.conv1_w, 1, 1, 1, 1, 1, 1, 1)
            .add(&self.conv1_b.reshape(&[1, 1, 1, -1]));
        let h = snake_2d_per_freq(&h, &self.alpha, &self.inv_beta)?;
        let h = self.tconv.forward(&h)?;
        Ok(h.add(&shortcut))
    }
}

/// Complete 48 kHz stereo spectral audio decoder for ACE-Music.
pub struct AceMusicAudioDecoder {
    config: AudioDecoderConfig,
    fp16: bool,
    bottleneck: Bottleneck1d,
    pre_split_block: DecoderBlock2d,
    decoder_stream: Vec<DecoderBlock2d>,
    output_conv_w: Array,
    output_conv_b: Array,
    hann_window: Array,
}

impl AceMusicAudioDecoder {
    /// Load `decoder/` (`config.json`, `weights.safetensors`).
    pub fn load(decoder_dir: &Path, fp32: bool) -> Result<Self> {
        let config = AudioDecoderConfig::from_file(&decoder_dir.join("config.json"))?;
        let weights_path = decoder_dir.join("weights.safetensors");
        let mut weights = load_safetensors_all(&weights_path)?;
        let fp16 = !fp32;

        let bottleneck = Bottleneck1d::load(&mut weights, fp16)?;
        let pre_split_block = DecoderBlock2d::load("pre_split_block", (1, 1), &mut weights, fp16)?;
        let mut decoder_stream = Vec::with_capacity(STREAM_STRIDES.len());
        for (i, &stride) in STREAM_STRIDES.iter().enumerate() {
            let prefix = format!("decoder_stream.{i}");
            decoder_stream.push(DecoderBlock2d::load(&prefix, stride, &mut weights, fp16)?);
        }

        let output_conv_w = cast_decoder_weight(
            weights
                .remove("output_conv.weight")
                .ok_or_else(|| MusicError::Decoder("missing output_conv.weight".into()))?,
            fp16,
        )?;
        let output_conv_b = cast_decoder_weight(
            weights
                .remove("output_conv.bias")
                .ok_or_else(|| MusicError::Decoder("missing output_conv.bias".into()))?,
            fp16,
        )?;

        let hann = periodic_hann_window(config.fft_size as usize);
        let hann_window = Array::from_f32_slice(&hann, &[config.fft_size]);

        Ok(Self {
            config,
            fp16,
            bottleneck,
            pre_split_block,
            decoder_stream,
            output_conv_w,
            output_conv_b,
            hann_window,
        })
    }

    /// Decoder configuration accessor.
    pub fn config(&self) -> &AudioDecoderConfig {
        &self.config
    }

    /// Decode `[T, 128]` 25 Hz audio latents to interleaved/stacked `[samples, 2]` f32 stereo PCM
    /// starting at sample `start_sample` (`start_sample == 0` decodes the whole tensor).
    pub fn decode(&self, latent: &Array, start_sample: usize) -> Result<Array> {
        if latent.ndim() != 2 || latent.dim(1) != self.config.latent_channels {
            return Err(MusicError::Decoder(format!(
                "expected latent shape [T, {}], got {:?}",
                self.config.latent_channels,
                latent.shape()
            )));
        }
        let total_frames = latent.dim(0) as usize;
        let spl = self.config.samples_per_latent;
        if start_sample > total_frames * spl {
            return Err(MusicError::Decoder(format!(
                "start_sample {start_sample} exceeds {} total samples",
                total_frames * spl
            )));
        }
        if start_sample == total_frames * spl || total_frames == 0 {
            return Ok(Array::zeros_f32(&[0, 2]));
        }

        let chunk = self.config.chunk_frames;
        let overlap = self.config.chunk_overlap;
        let step = chunk.saturating_sub(overlap).max(1);
        let last = total_frames.saturating_sub(chunk);

        let mut starts: Vec<usize> = (0..last).step_by(step).collect();
        starts.push(last);

        let mut position = start_sample;
        let mut pieces: Vec<Array> = Vec::with_capacity(starts.len());
        for &start in &starts {
            let end = total_frames.min(start + chunk);
            let stable_end = if start == last {
                end
            } else {
                end - overlap / 2
            };
            if stable_end * spl <= position {
                continue;
            }
            let sub_latent = latent.slice(&[start as i32, 0], &[end as i32, latent.dim(1)]);
            let chunk_pcm = self.decode_chunk(&sub_latent)?;
            let lo = (position - start * spl) as i32;
            let hi = ((stable_end - start) * spl) as i32;
            let slice = chunk_pcm.slice(&[lo, 0], &[hi, 2]);
            slice.eval();
            pieces.push(slice);
            position = stable_end * spl;
        }

        if pieces.is_empty() {
            return Ok(Array::zeros_f32(&[0, 2]));
        }
        if pieces.len() == 1 {
            return Ok(pieces.pop().expect("len 1"));
        }
        let refs: Vec<&Array> = pieces.iter().collect();
        let combined = ops::concatenate_axis(&refs, 0);
        combined.eval();
        Ok(combined)
    }

    fn decode_chunk(&self, latent: &Array) -> Result<Array> {
        let frames = latent.dim(0);
        let target_dtype = if self.fp16 {
            Dtype::Float16
        } else {
            Dtype::Float32
        };
        let x = if latent.dtype() != target_dtype {
            latent.as_dtype(target_dtype.as_i32())
        } else {
            latent.clone()
        };
        let x = x.reshape(&[1, frames, self.config.latent_channels]);

        let z = self.bottleneck.forward(&x);
        // [1, T, 8192] -> [1, T, 1024, 8] -> [1, T, 8, 1024]
        let z = z
            .reshape(&[1, frames, 8 * self.config.width, 8])
            .transpose_axes(&[0, 1, 3, 2]);
        let z = self.pre_split_block.forward(&z)?;
        let halves = ops::split(&z, 2, -1);
        // Batch stereo L/R into [2, T, 8, 512] so both channels share every GPU launch.
        let lr_batch = ops::concatenate_axis(&[&halves[0], &halves[1]], 0);
        let stereo = self
            .decode_branch(&lr_batch)?
            .as_dtype(Dtype::Float32.as_i32());

        let n_stft_frames = stereo.dim(1);
        let n_bins = stereo.dim(2); // 2048
        let parts = ops::split(&stereo, 2, -1);
        let re = parts[0].reshape(&[2, n_stft_frames, n_bins]);
        let im = parts[1].reshape(&[2, n_stft_frames, n_bins]);

        let re_padded = ops::pad(&re, &[(0, 0), (0, 0), (0, 1)], None, Some(0.0));
        let im_padded = ops::pad(&im, &[(0, 0), (0, 0), (0, 1)], None, Some(0.0));
        let spectrum = complex_from_real_imag(&re_padded, &im_padded)?;
        let time_frames = fft::irfft(&spectrum, Some(self.config.fft_size), -1);

        let out_len = (frames as usize * self.config.samples_per_latent) as i32;
        istft_overlap_add(
            &time_frames,
            &self.hann_window,
            self.config.fft_size,
            self.config.hop_size,
            out_len,
        )
        .map_err(|e| MusicError::Decoder(format!("ISTFT overlap-add failed: {e}")))
    }

    fn decode_branch(&self, z_in: &Array) -> Result<Array> {
        let mut z = z_in.clone();
        for block in &self.decoder_stream {
            z = block.forward(&z)?;
        }
        let out = z
            .conv2d(&self.output_conv_w, 1, 1, 3, 3, 1, 1, 1)
            .add(&self.output_conv_b.reshape(&[1, 1, 1, 2]));
        Ok(out)
    }
}

fn cast_decoder_weight(arr: Array, fp16: bool) -> Result<Array> {
    let target = if fp16 { Dtype::Float16 } else { Dtype::Float32 };
    if arr.dtype() != target {
        Ok(arr.as_dtype(target.as_i32()))
    } else {
        Ok(arr)
    }
}

fn snake_1d(x: &Array, alpha: &Array, inv_beta: &Array) -> Array {
    let a = alpha.reshape(&[1, 1, -1]);
    let ib = inv_beta.reshape(&[1, 1, -1]);
    let s = ops::sin(&x.multiply(&a));
    x.add(&s.square().multiply(&ib))
}

fn snake_2d_per_freq(x: &Array, alpha: &Array, inv_beta: &Array) -> Result<Array> {
    let total = (x.dim(0) * x.dim(1) * x.dim(2) * x.dim(3)).max(0);
    if total == 0 {
        return Ok(x.clone());
    }
    let kernel = snake_kernel()?;
    let outs = kernel.call(
        &[x, alpha, inv_beta],
        &[(x.shape(), x.dtype())],
        [total, 1, 1],
        [256, 1, 1],
        &[("T", TemplateArg::Dtype(x.dtype()))],
    )?;
    Ok(outs.into_iter().next().expect("1 output"))
}

fn interleave_frequency_phases(
    inp: &Array,
    b: i32,
    t_in: i32,
    f_in: i32,
    s_t: i32,
    s_f: i32,
    c_out: i32,
) -> Result<Array> {
    let t_out = t_in * s_t;
    let f_out = f_in * s_f;
    let out_shape = [b, t_out, f_out, c_out];
    let total = (b * t_out * f_out * c_out).max(0);
    if total == 0 {
        return Ok(ops::zeros_dtype(&out_shape, inp.dtype()));
    }
    let kernel = interleave_kernel()?;
    let outs = kernel.call(
        &[inp],
        &[(&out_shape, inp.dtype())],
        [total, 1, 1],
        [256, 1, 1],
        &[("ST", TemplateArg::Int(s_t)), ("SF", TemplateArg::Int(s_f))],
    )?;
    Ok(outs.into_iter().next().expect("1 output"))
}

fn nearest_upsample_2d(x: &Array, st: i32, sf: i32) -> Array {
    let b = x.dim(0);
    let t = x.dim(1);
    let f = x.dim(2);
    let c = x.dim(3);
    let mut y = x.clone();
    if st > 1 {
        y = ops::broadcast_to(&y.reshape(&[b, t, 1, f, c]), &[b, t, st, f, c]).reshape(&[
            b,
            t * st,
            f,
            c,
        ]);
    }
    if sf > 1 {
        y = ops::broadcast_to(&y.reshape(&[b, t * st, f, 1, c]), &[b, t * st, f, sf, c])
            .reshape(&[b, t * st, f * sf, c]);
    }
    y
}

fn decompose_axis_phases(kernel: i32, stride: i32) -> Vec<(i32, i32, Vec<i32>)> {
    let pad = (kernel - stride) / 2;
    let mut out = Vec::with_capacity(stride as usize);
    for phase in 0..stride {
        let mut pairs: Vec<(i32, i32)> = Vec::new();
        let mut k = (phase + pad).rem_euclid(stride);
        while k < kernel {
            let m = (phase + pad - k) / stride;
            pairs.push((m, k));
            k += stride;
        }
        // Sort by increasing input offset m so `conv2d` reads contiguous receptive fields.
        pairs.sort_by_key(|&(m, _)| m);
        let min_m = pairs.first().map_or(0, |&(m, _)| m);
        let max_m = pairs.last().map_or(0, |&(m, _)| m);
        let pad_left = (-min_m).max(0);
        let pad_right = max_m.max(0);
        let indices: Vec<i32> = pairs.into_iter().map(|(_, k)| k).collect();
        out.push((pad_left, pad_right, indices));
    }
    out
}

fn extract_subkernel(
    weight: &Array,
    c_out: i32,
    kt_indices: &[i32],
    kf_indices: &[i32],
    c_in: i32,
) -> Array {
    let kt_arr = Array::from_slice(kt_indices, &[kt_indices.len() as i32]);
    let kf_arr = Array::from_slice(kf_indices, &[kf_indices.len() as i32]);
    let wt = weight.take_axis(&kt_arr, 1);
    wt.take_axis(&kf_arr, 2).reshape(&[
        c_out,
        kt_indices.len() as i32,
        kf_indices.len() as i32,
        c_in,
    ])
}

fn complex_from_real_imag(re: &Array, im: &Array) -> Result<Array> {
    let ch = re.dim(0);
    let frames = re.dim(1);
    let bins = re.dim(2);
    let re_f32 = if re.dtype() != Dtype::Float32 {
        re.as_dtype(Dtype::Float32.as_i32())
    } else {
        re.clone()
    };
    let im_f32 = if im.dtype() != Dtype::Float32 {
        im.as_dtype(Dtype::Float32.as_i32())
    } else {
        im.clone()
    };
    let interleaved = ops::stack_axis(&[re_f32, im_f32], -1).reshape(&[ch, frames, bins * 2]);
    Ok(interleaved.view(Dtype::Complex64))
}

fn load_safetensors_all(path: &Path) -> Result<HashMap<String, Array>> {
    let path_str = path.to_string_lossy();
    let entries = try_load_safetensors_shard(&path_str)
        .map_err(|e| MusicError::Decoder(format!("load shard {}: {e}", path.display())))?;
    Ok(entries.into_iter().collect())
}

fn periodic_hann_window(n: usize) -> Vec<f32> {
    let denom = n as f64;
    (0..n)
        .map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * (i as f64) / denom).cos()) as f32)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_conv_transpose_2d(
        x: &[f32],
        w: &[f32], // [C_out, K_T, K_F, C_in]
        b: &[f32],
        shape_x: [usize; 4], // [B, T, F, C_in]
        shape_w: [usize; 4], // [C_out, K_T, K_F, C_in]
        stride: (usize, usize),
    ) -> Vec<f32> {
        let [batch, t_in, f_in, c_in] = shape_x;
        let [c_out, k_t, k_f, _] = shape_w;
        let (st, sf) = stride;
        let pad_t = (k_t - st) / 2;
        let pad_f = (k_f - sf) / 2;
        let t_out = t_in * st;
        let f_out = f_in * sf;
        let mut out = vec![0.0f32; batch * t_out * f_out * c_out];

        for bi in 0..batch {
            for ti in 0..t_in {
                for fi in 0..f_in {
                    for ci in 0..c_in {
                        let xv = x[((bi * t_in + ti) * f_in + fi) * c_in + ci];
                        for kt in 0..k_t {
                            let yo_raw_t = ti * st + kt;
                            if yo_raw_t < pad_t || yo_raw_t - pad_t >= t_out {
                                continue;
                            }
                            let yt = yo_raw_t - pad_t;
                            for kf in 0..k_f {
                                let yo_raw_f = fi * sf + kf;
                                if yo_raw_f < pad_f || yo_raw_f - pad_f >= f_out {
                                    continue;
                                }
                                let yf = yo_raw_f - pad_f;
                                for co in 0..c_out {
                                    let wv = w[((co * k_t + kt) * k_f + kf) * c_in + ci];
                                    out[((bi * t_out + yt) * f_out + yf) * c_out + co] += xv * wv;
                                }
                            }
                        }
                    }
                }
            }
            for yt in 0..t_out {
                for yf in 0..f_out {
                    for (co, &bv) in b.iter().enumerate() {
                        out[((bi * t_out + yt) * f_out + yf) * c_out + co] += bv;
                    }
                }
            }
        }
        out
    }

    #[test]
    fn polyphase_conv2d_matches_naive_conv_transpose2d_for_all_stream_strides() {
        let cases = [
            ((1, 1), (3, 3)),
            ((2, 2), (4, 4)),
            ((1, 2), (3, 4)),
            ((1, 4), (3, 8)),
        ];
        for ((st, sf), (kt, kf)) in cases {
            let b = 1usize;
            let t_in = 5usize;
            let f_in = 6usize;
            let c_in = 3usize;
            let c_out = 4usize;

            let x_data: Vec<f32> = (0..(b * t_in * f_in * c_in))
                .map(|i| ((i as f32) * 0.13).sin())
                .collect();
            let w_data: Vec<f32> = (0..(c_out * kt * kf * c_in))
                .map(|i| ((i as f32) * 0.07).cos() * 0.5)
                .collect();
            let b_data: Vec<f32> = (0..c_out).map(|i| 0.1 * (i as f32 - 1.5)).collect();

            let x_arr =
                Array::from_f32_slice(&x_data, &[b as i32, t_in as i32, f_in as i32, c_in as i32]);
            let w_arr =
                Array::from_f32_slice(&w_data, &[c_out as i32, kt as i32, kf as i32, c_in as i32]);
            let b_arr = Array::from_f32_slice(&b_data, &[c_out as i32]);

            let tconv =
                TransposedConv2dPhases::from_weight(w_arr, b_arr, (st as i32, sf as i32)).unwrap();
            let got = tconv.forward(&x_arr).unwrap();
            got.eval();
            let want = naive_conv_transpose_2d(
                &x_data,
                &w_data,
                &b_data,
                [b, t_in, f_in, c_in],
                [c_out, kt, kf, c_in],
                (st, sf),
            );
            assert_eq!(
                got.shape(),
                &[
                    b as i32,
                    (t_in * st) as i32,
                    (f_in * sf) as i32,
                    c_out as i32
                ]
            );
            let got_slice = got.as_slice::<f32>();
            for (idx, (&g, &w)) in got_slice.iter().zip(want.iter()).enumerate() {
                assert!(
                    (g - w).abs() < 1e-4,
                    "stride ({st},{sf}) mismatch at {idx}: got {g} want {w}"
                );
            }
        }
    }

    #[test]
    fn istft_overlap_add_reconstructs_constant_wave() {
        let nfft = 4096usize;
        let hop = 480usize;
        let frames = 8usize; // 2 latent frames -> 8 * 480 = 3840 samples
        let out_len = frames * hop;

        let hann = periodic_hann_window(nfft);
        let window_arr = Array::from_f32_slice(&hann, &[nfft as i32]);
        // Each frame holds the constant signal c = 0.25 (left), -0.5 (right) multiplied by window.
        let mut frame_data = vec![0.0f32; 2 * frames * nfft];
        for k in 0..frames {
            for tau in 0..nfft {
                frame_data[k * nfft + tau] = 0.25 * hann[tau];
                frame_data[(frames + k) * nfft + tau] = -0.5 * hann[tau];
            }
        }
        let frames_arr = Array::from_f32_slice(&frame_data, &[2, frames as i32, nfft as i32]);
        let out = istft_overlap_add(
            &frames_arr,
            &window_arr,
            nfft as i32,
            hop as i32,
            out_len as i32,
        )
        .unwrap();
        out.eval();
        assert_eq!(out.shape(), &[out_len as i32, 2]);
        let s = out.as_slice::<f32>();
        for i in 0..out_len {
            assert!((s[2 * i] - 0.25).abs() < 1e-4, "left at {i}: {}", s[2 * i]);
            assert!(
                (s[2 * i + 1] + 0.5).abs() < 1e-4,
                "right at {i}: {}",
                s[2 * i + 1]
            );
        }
    }

    #[test]
    fn snake_per_frequency_uses_precise_sin_and_supports_batch_2() {
        // Test large arguments where fast metal::sin degrades vs metal::precise::sin.
        let x_vals = [
            1000.0f32, -500.25, 0.3, 1234.5, 2000.75, -1500.0, 0.0, 777.125,
        ];
        let alpha_vals = [1.25f32, 0.75];
        let inv_beta_vals = [0.5f32, 2.0];
        let x = Array::from_f32_slice(&x_vals, &[2, 2, 2, 1]);
        let alpha = Array::from_f32_slice(&alpha_vals, &[2]);
        let inv_beta = Array::from_f32_slice(&inv_beta_vals, &[2]);
        let out = snake_2d_per_freq(&x, &alpha, &inv_beta).unwrap();
        out.eval();
        let got = out.as_slice::<f32>();
        for (idx, &g) in got.iter().enumerate() {
            let f = idx % 2;
            let xv = x_vals[idx] as f64;
            let s = (xv * alpha_vals[f] as f64).sin();
            let want = (xv + s * s * inv_beta_vals[f] as f64) as f32;
            assert!(
                (g - want).abs() < 1e-3,
                "snake mismatch at {idx}: got {g} want {want}"
            );
        }
    }

    #[test]
    fn decoder_batch_2_stereo_matches_separate_branches() {
        let mut weights = HashMap::new();
        let c_in = 4i32;
        let c_out = 4i32;
        let f_in = 3i32;
        let stride = (2, 2);
        weights.insert("b.act.alpha".into(), Array::ones(&[f_in], Dtype::Float32));
        weights.insert(
            "b.act.inverse_beta".into(),
            Array::ones(&[f_in], Dtype::Float32),
        );
        weights.insert(
            "b.conv1.weight".into(),
            Array::from_f32_slice(
                &(0..(c_out * 3 * 3 * c_in))
                    .map(|i| ((i as f32) * 0.11).sin() * 0.2)
                    .collect::<Vec<_>>(),
                &[c_out, 3, 3, c_in],
            ),
        );
        weights.insert(
            "b.conv1.bias".into(),
            Array::zeros(&[c_out], Dtype::Float32),
        );
        weights.insert(
            "b.transposed_conv.weight".into(),
            Array::from_f32_slice(
                &(0..(c_out * 4 * 4 * c_out))
                    .map(|i| ((i as f32) * 0.07).cos() * 0.2)
                    .collect::<Vec<_>>(),
                &[c_out, 4, 4, c_out],
            ),
        );
        weights.insert(
            "b.transposed_conv.bias".into(),
            Array::zeros(&[c_out], Dtype::Float32),
        );
        weights.insert(
            "b.projection.weight".into(),
            Array::from_f32_slice(
                &(0..(c_out * c_in))
                    .map(|i| ((i as f32) * 0.19).sin() * 0.2)
                    .collect::<Vec<_>>(),
                &[c_out, c_in],
            ),
        );
        weights.insert(
            "b.projection.bias".into(),
            Array::zeros(&[c_out], Dtype::Float32),
        );

        let block = DecoderBlock2d::load("b", stride, &mut weights, false).unwrap();
        let l = Array::from_f32_slice(
            &(0..(2 * f_in * c_in))
                .map(|i| ((i as f32) * 0.23).sin())
                .collect::<Vec<_>>(),
            &[1, 2, f_in, c_in],
        );
        let r = Array::from_f32_slice(
            &(0..(2 * f_in * c_in))
                .map(|i| ((i as f32) * 0.31).cos())
                .collect::<Vec<_>>(),
            &[1, 2, f_in, c_in],
        );
        let out_l = block.forward(&l).unwrap();
        let out_r = block.forward(&r).unwrap();
        let seq = ops::concatenate_axis(&[&out_l, &out_r], 0);
        let batched = block.forward(&ops::concatenate_axis(&[&l, &r], 0)).unwrap();
        seq.eval();
        batched.eval();
        assert_eq!(batched.shape(), seq.shape());
        for (i, (&a, &b)) in batched
            .as_slice::<f32>()
            .iter()
            .zip(seq.as_slice::<f32>())
            .enumerate()
        {
            assert!((a - b).abs() < 1e-5, "batch-2 mismatch at {i}: {a} vs {b}");
        }
    }

    #[test]
    fn load_safetensors_all_rejects_unbounded_header() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bogus.safetensors");
        // Advertise a 10 GiB header on a 16-byte file.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(10u64 << 30).to_le_bytes());
        bytes.extend_from_slice(b"{}      ");
        std::fs::write(&path, bytes).unwrap();
        assert!(load_safetensors_all(&path).is_err());
    }
}
