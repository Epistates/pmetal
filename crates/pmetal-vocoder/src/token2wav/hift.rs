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

/// Reconstruct a PyTorch `weight_norm` tensor from `(original0 = g, original1 = v)`
/// by taking the L2 norm over **all trailing axes** `1..v.ndim()`.
pub fn reconstruct_weight_norm_trailing(g: &Array, v: &Array) -> Array {
    let gf = g.as_dtype(Dtype::Float32);
    let vf = v.as_dtype(Dtype::Float32);
    let axes: Vec<i32> = (1..vf.ndim()).collect();
    let v_norm = vf
        .square()
        .sum_axes(&axes, true)
        .sqrt()
        .add(&Array::from_f32(1e-12));
    gf.multiply(&vf.divide(&v_norm))
}

fn merge_weight_norm_map(mut raw: HashMap<String, Array>) -> Result<HashMap<String, Array>> {
    let mut pairs: HashMap<String, (Option<Array>, Option<Array>)> = HashMap::new();
    let mut out = HashMap::new();
    for (k, v) in raw.drain() {
        if let Some(prefix) = k.strip_suffix(".parametrizations.weight.original0") {
            pairs.entry(format!("{prefix}.weight")).or_default().0 = Some(v);
        } else if let Some(prefix) = k.strip_suffix(".parametrizations.weight.original1") {
            pairs.entry(format!("{prefix}.weight")).or_default().1 = Some(v);
        } else {
            out.insert(k, v);
        }
    }
    for (key, (g, v)) in pairs {
        let (Some(g), Some(v)) = (g, v) else {
            return Err(VocoderError::WeightLoad(format!(
                "incomplete weight_norm pair for `{key}`"
            )));
        };
        let w = reconstruct_weight_norm_trailing(&g, &v);
        w.eval();
        out.insert(key, w);
    }
    Ok(out)
}

fn elu(x: &Array) -> Array {
    let zero = Array::from_f32(0.0);
    let one = Array::from_f32(1.0);
    ops::where_fn(&x.gt(&zero), x, &x.exp().subtract(&one))
}

fn linear_interp_1d(x: &Array, new_size: usize) -> Array {
    // x: [B, T, C]
    let t = x.dim(1) as usize;
    if new_size == t || t <= 1 {
        return if new_size == t {
            x.clone()
        } else {
            ops::broadcast_to(x, &[x.dim(0), new_size as i32, x.dim(2)])
        };
    }
    let pos = ops::linspace(0.0, (t - 1) as f32, new_size as i32, Dtype::Float32);
    let low = ops::floor(&pos).as_dtype(Dtype::Int32);
    let high = ops::minimum(
        &low.add(&Array::from_i32(1)),
        &Array::from_i32((t - 1) as i32),
    );
    let w = ops::expand_dims(&pos.subtract(&low.as_dtype(Dtype::Float32)), 1);
    let w = ops::expand_dims(&w, 0); // [1, new_size, 1]
    let lo_v = x.take_axis(&low, 1);
    let hi_v = x.take_axis(&high, 1);
    lo_v.add(&w.multiply(&hi_v.subtract(&lo_v)))
}

#[derive(Debug)]
struct SnakeAct {
    alpha: Array, // [1, C, 1]
}

impl SnakeAct {
    fn forward_nct(&self, x: &Array) -> Array {
        let abs_a = ops::abs(&self.alpha);
        let sign_a = ops::where_fn(
            &ops::greater_equal(&self.alpha, &Array::from_f32(0.0)),
            &Array::from_f32(1.0),
            &Array::from_f32(-1.0),
        );
        let clamped = ops::where_fn(
            &abs_a.lt(&Array::from_f32(1e-9)),
            &Array::from_f32(1e-4),
            &sign_a.multiply(&ops::maximum(&abs_a, &Array::from_f32(1e-4))),
        );
        let s = ops::sin(&x.multiply(&self.alpha));
        x.add(&s.square().divide(&clamped))
    }
}

#[derive(Debug)]
struct HiftConv1d {
    weight: Array, // [out, kernel, in]
    bias: Array,
    stride: i32,
    padding: i32,
    dilation: i32,
    pad_left: i32,
    pad_right: i32,
}

impl HiftConv1d {
    fn forward_nct(&self, x: &Array) -> Array {
        let mut h = x.transpose_axes(&[0, 2, 1]);
        if self.pad_left > 0 || self.pad_right > 0 {
            h = ops::pad(
                &h,
                &[(0, 0), (self.pad_left, self.pad_right), (0, 0)],
                None,
                None,
            );
        }
        let y = ops::conv1d(
            &h,
            &self.weight,
            self.stride,
            self.padding,
            self.dilation,
            1,
        )
        .add(&self.bias);
        y.transpose_axes(&[0, 2, 1])
    }
}

#[derive(Debug)]
struct HiftResBlock {
    convs1: [HiftConv1d; 3],
    convs2: [HiftConv1d; 3],
    acts1: [SnakeAct; 3],
    acts2: [SnakeAct; 3],
}

impl HiftResBlock {
    fn forward_nct(&self, mut x: Array) -> Array {
        for i in 0..3 {
            let h = self.acts1[i].forward_nct(&x);
            let h = self.convs1[i].forward_nct(&h);
            let h = self.acts2[i].forward_nct(&h);
            let h = self.convs2[i].forward_nct(&h);
            x = x.add(&h);
        }
        x
    }
}

#[derive(Debug)]
struct SourceModuleHnNsf {
    l_linear: nn::Linear,
    sampling_rate: f32,
    nb_harmonics: usize,
    sine_amp: f32,
    noise_std: f32,
    voiced_threshold: f32,
    upsample_scale: usize,
}

impl SourceModuleHnNsf {
    fn deterministic_normal(shape: &[i32], seed: u64) -> Array {
        let numel: usize = shape.iter().map(|&d| d as usize).product();
        let mut out = Vec::with_capacity(numel);
        let mut st = seed;
        let mut next_u01 = || -> f64 {
            st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = st;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 11) as f64 + 0.5) * (1.0 / (1u64 << 53) as f64)
        };
        while out.len() < numel {
            let u1 = next_u01().max(1e-12);
            let u2 = next_u01();
            let r = (-2.0 * u1.ln()).sqrt();
            let th = 2.0 * std::f64::consts::PI * u2;
            out.push((r * th.cos()) as f32);
            if out.len() < numel {
                out.push((r * th.sin()) as f32);
            }
        }
        Array::from_f32_slice(&out, shape)
    }

    /// Input `f0_up`: `[B, T_s, 1]` -> output `[B, 1, T_s]`.
    fn forward(&self, f0_up: &Array) -> Array {
        let (_b, t_s) = (f0_up.dim(0), f0_up.dim(1) as usize);
        let h_count = self.nb_harmonics + 1; // 9
        let mults: Vec<f32> = (1..=h_count).map(|i| i as f32).collect();
        let mult_arr = Array::from_f32_slice(&mults, &[1, 1, h_count as i32]);
        let fn_hz = f0_up.multiply(&mult_arr);
        let ratio = fn_hz.divide(&Array::from_f32(self.sampling_rate));
        let rad = ratio.subtract(&ops::floor(&ratio));
        // Interpolation-based phase matching StepAudio2 SineGen(use_interpolation=True).
        let t_down = (t_s / self.upsample_scale).max(1);
        let rad_down = linear_interp_1d(&rad, t_down);
        let phase_down = ops::cumsum(&rad_down, 1).multiply(&Array::from_f32(
            2.0 * std::f32::consts::PI * self.upsample_scale as f32,
        ));
        let phase_up = linear_interp_1d(&phase_down, t_s);
        let sines = ops::sin(&phase_up).multiply(&Array::from_f32(self.sine_amp));

        let uv = f0_up
            .gt(&Array::from_f32(self.voiced_threshold))
            .as_dtype(Dtype::Float32);
        let noise_amp = uv.multiply(&Array::from_f32(self.noise_std)).add(
            &Array::from_f32(1.0)
                .subtract(&uv)
                .multiply(&Array::from_f32(self.sine_amp / 3.0)),
        );
        let noise = Self::deterministic_normal(sines.shape(), 1337).multiply(&noise_amp);
        let exc = sines.multiply(&uv).add(&noise); // [B, T_s, 9]
        let merged = ops::tanh(&self.l_linear.forward(&exc)); // [B, T_s, 1]
        merged.transpose_axes(&[0, 2, 1])
    }
}

/// Real-matrix DFT / IDFT for `n_fft = 16, hop_len = 4` avoiding complex arrays.
#[derive(Debug)]
struct SmallStft16 {
    window: Array,   // [16]
    dft_cos: Array,  // [16, 9]
    dft_sin: Array,  // [16, 9]
    idft_cos: Array, // [9, 16]
    idft_sin: Array, // [9, 16]
}

impl SmallStft16 {
    fn new() -> Result<Self> {
        let n = N_FFT as usize;
        let f = N_FREQS as usize;
        let window = hann_window(N_FFT, true)?;
        let mut dft_cos = vec![0.0f32; n * f];
        let mut dft_sin = vec![0.0f32; n * f];
        let mut idft_cos = vec![0.0f32; f * n];
        let mut idft_sin = vec![0.0f32; f * n];
        for t in 0..n {
            for k in 0..f {
                let phase = 2.0 * std::f64::consts::PI * ((t * k) % n) as f64 / n as f64;
                let c = phase.cos() as f32;
                let s = phase.sin() as f32;
                dft_cos[t * f + k] = c;
                dft_sin[t * f + k] = -s;
                let w = if k == 0 || k == n / 2 { 1.0 } else { 2.0 } / n as f64;
                idft_cos[k * n + t] = (w * phase.cos()) as f32;
                idft_sin[k * n + t] = (-w * phase.sin()) as f32;
            }
        }
        Ok(Self {
            window,
            dft_cos: Array::from_f32_slice(&dft_cos, &[N_FFT, N_FREQS]),
            dft_sin: Array::from_f32_slice(&dft_sin, &[N_FFT, N_FREQS]),
            idft_cos: Array::from_f32_slice(&idft_cos, &[N_FREQS, N_FFT]),
            idft_sin: Array::from_f32_slice(&idft_sin, &[N_FREQS, N_FFT]),
        })
    }

    /// Input `s`: `[B, T_s]` -> output `[B, 18, F]` (`[real; imag]`).
    fn stft(&self, s: &Array) -> Array {
        let b = s.dim(0);
        let pad = N_FFT / 2; // 8
        let padded = if s.dim(1) > pad {
            ops::pad(s, &[(0, 0), (pad, pad)], Some(ops::PadMode::Reflect), None)
        } else {
            ops::pad(s, &[(0, 0), (pad, pad)], None, None)
        };
        let frames = (padded.dim(1) - N_FFT) / HOP_LEN + 1;
        let span = frames * HOP_LEN;
        let p0 = ops::slice_axis(&padded, 1, 0, span).reshape(&[b, frames, HOP_LEN]);
        let p1 =
            ops::slice_axis(&padded, 1, HOP_LEN, HOP_LEN + span).reshape(&[b, frames, HOP_LEN]);
        let p2 = ops::slice_axis(&padded, 1, 2 * HOP_LEN, 2 * HOP_LEN + span)
            .reshape(&[b, frames, HOP_LEN]);
        let p3 = ops::slice_axis(&padded, 1, 3 * HOP_LEN, 3 * HOP_LEN + span)
            .reshape(&[b, frames, HOP_LEN]);
        let framed = ops::concatenate_axis(&[&p0, &p1, &p2, &p3], 2).multiply(&self.window);
        let re = framed.matmul(&self.dft_cos);
        let im = framed.matmul(&self.dft_sin);
        ops::concatenate_axis(&[&re, &im], 2).transpose_axes(&[0, 2, 1])
    }

    /// Inputs `magnitude`, `phase`: `[B, 9, F]` -> output `[B, T_out]`.
    fn istft(&self, magnitude: &Array, phase: &Array) -> Result<Array> {
        let mag = ops::clip(magnitude, None, Some(&Array::from_f32(100.0)));
        let re = mag.multiply(&ops::cos(phase)).transpose_axes(&[0, 2, 1]); // [B, F, 9]
        let im = mag.multiply(&ops::sin(phase)).transpose_axes(&[0, 2, 1]);
        // `istft_overlap_add` applies the synthesis window inside the Metal kernel.
        let frames = re.matmul(&self.idft_cos).add(&im.matmul(&self.idft_sin)); // [B, F, 16]
        let out_len = ((frames.dim(1) - 1) * HOP_LEN).max(0);
        let ola = istft_overlap_add(&frames, &self.window, N_FFT, HOP_LEN, out_len)?;
        Ok(ola.transpose_axes(&[1, 0])) // [B, out_len]
    }
}

#[derive(Debug)]
struct F0Predictor {
    convs: [HiftConv1d; 5],
    classifier: nn::Linear,
}

impl F0Predictor {
    fn forward(&self, mel_bct: &Array) -> Array {
        let mut h = mel_bct.clone();
        for c in &self.convs {
            h = elu(&c.forward_nct(&h));
        }
        let f0 = self.classifier.forward(&h.transpose_axes(&[0, 2, 1]));
        ops::abs(&f0) // [B, T, 1]
    }
}

fn load_hift_conv1d(
    map: &mut HashMap<String, Array>,
    prefix: &str,
    stride: i32,
    padding: i32,
    dilation: i32,
    pad_left: i32,
    pad_right: i32,
) -> Result<HiftConv1d> {
    let w = map
        .remove(&format!("{prefix}.weight"))
        .ok_or_else(|| VocoderError::WeightLoad(format!("HiFT missing `{prefix}.weight`")))?
        .transpose_axes(&[0, 2, 1]);
    w.eval();
    let b = map
        .remove(&format!("{prefix}.bias"))
        .ok_or_else(|| VocoderError::WeightLoad(format!("HiFT missing `{prefix}.bias`")))?;
    b.eval();
    Ok(HiftConv1d {
        weight: w,
        bias: b,
        stride,
        padding,
        dilation,
        pad_left,
        pad_right,
    })
}

fn load_snake(map: &mut HashMap<String, Array>, key: &str) -> Result<SnakeAct> {
    let a = map
        .remove(key)
        .ok_or_else(|| VocoderError::WeightLoad(format!("HiFT missing `{key}`")))?;
    let shaped = a.reshape(&[1, a.dim(0), 1]);
    shaped.eval();
    Ok(SnakeAct { alpha: shaped })
}

fn load_resblock(
    map: &mut HashMap<String, Array>,
    prefix: &str,
    kernel: i32,
    causal: bool,
) -> Result<HiftResBlock> {
    let pad_for = |d: i32| -> (i32, i32) {
        if causal {
            ((kernel - 1) * d, 0)
        } else {
            let p = (kernel * d - d) / 2;
            (p, p)
        }
    };
    let make_conv = |m: &mut HashMap<String, Array>, name: String, d: i32| {
        let (pl, pr) = pad_for(d);
        if causal {
            load_hift_conv1d(m, &name, 1, 0, d, pl, pr)
        } else {
            load_hift_conv1d(m, &name, 1, pl, d, 0, 0)
        }
    };
    Ok(HiftResBlock {
        convs1: [
            make_conv(map, format!("{prefix}.convs1.0"), DILATIONS[0])?,
            make_conv(map, format!("{prefix}.convs1.1"), DILATIONS[1])?,
            make_conv(map, format!("{prefix}.convs1.2"), DILATIONS[2])?,
        ],
        convs2: [
            make_conv(map, format!("{prefix}.convs2.0"), 1)?,
            make_conv(map, format!("{prefix}.convs2.1"), 1)?,
            make_conv(map, format!("{prefix}.convs2.2"), 1)?,
        ],
        acts1: [
            load_snake(map, &format!("{prefix}.activations1.0.alpha"))?,
            load_snake(map, &format!("{prefix}.activations1.1.alpha"))?,
            load_snake(map, &format!("{prefix}.activations1.2.alpha"))?,
        ],
        acts2: [
            load_snake(map, &format!("{prefix}.activations2.0.alpha"))?,
            load_snake(map, &format!("{prefix}.activations2.1.alpha"))?,
            load_snake(map, &format!("{prefix}.activations2.2.alpha"))?,
        ],
    })
}

fn load_source_module(map: &mut HashMap<String, Array>) -> Result<SourceModuleHnNsf> {
    let w = map.remove("m_source.l_linear.weight").ok_or_else(|| {
        VocoderError::WeightLoad("HiFT missing `m_source.l_linear.weight`".into())
    })?;
    let b = map
        .remove("m_source.l_linear.bias")
        .ok_or_else(|| VocoderError::WeightLoad("HiFT missing `m_source.l_linear.bias`".into()))?;
    w.eval();
    b.eval();
    Ok(SourceModuleHnNsf {
        l_linear: nn::Linear::from_weight(w, Some(b)),
        sampling_rate: 24_000.0,
        nb_harmonics: 8,
        sine_amp: 0.1,
        noise_std: 0.003,
        voiced_threshold: 10.0,
        upsample_scale: UPSAMPLE_SCALE as usize,
    })
}

fn load_f0_predictor(map: &mut HashMap<String, Array>, causal: bool) -> Result<F0Predictor> {
    let convs = if causal {
        [
            // CosyVoice3 CausalConvRNNF0Predictor: condnet.0 k=4 with right lookahead 3.
            load_hift_conv1d(map, "f0_predictor.condnet.0", 1, 0, 1, 0, 3)?,
            load_hift_conv1d(map, "f0_predictor.condnet.2", 1, 0, 1, 2, 0)?,
            load_hift_conv1d(map, "f0_predictor.condnet.4", 1, 0, 1, 2, 0)?,
            load_hift_conv1d(map, "f0_predictor.condnet.6", 1, 0, 1, 2, 0)?,
            load_hift_conv1d(map, "f0_predictor.condnet.8", 1, 0, 1, 2, 0)?,
        ]
    } else {
        [
            load_hift_conv1d(map, "f0_predictor.condnet.0", 1, 1, 1, 0, 0)?,
            load_hift_conv1d(map, "f0_predictor.condnet.2", 1, 1, 1, 0, 0)?,
            load_hift_conv1d(map, "f0_predictor.condnet.4", 1, 1, 1, 0, 0)?,
            load_hift_conv1d(map, "f0_predictor.condnet.6", 1, 1, 1, 0, 0)?,
            load_hift_conv1d(map, "f0_predictor.condnet.8", 1, 1, 1, 0, 0)?,
        ]
    };
    let cw = map
        .remove("f0_predictor.classifier.weight")
        .ok_or_else(|| VocoderError::WeightLoad("HiFT missing classifier.weight".into()))?;
    let cb = map
        .remove("f0_predictor.classifier.bias")
        .ok_or_else(|| VocoderError::WeightLoad("HiFT missing classifier.bias".into()))?;
    cw.eval();
    cb.eval();
    Ok(F0Predictor {
        convs,
        classifier: nn::Linear::from_weight(cw, Some(cb)),
    })
}

fn load_hift_map(path: &Path) -> Result<HashMap<String, Array>> {
    let sd = load_torch(path, None)?;
    let raw: HashMap<String, Array> = sd
        .keys()
        .filter_map(|k| {
            sd.get(k).map(|v| {
                (
                    k.strip_prefix("generator.").unwrap_or(k).to_string(),
                    v.clone(),
                )
            })
        })
        .collect();
    merge_weight_norm_map(raw)
}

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weight_norm_reconstructs_across_all_trailing_axes() {
        // g shape [2, 1, 1], v shape [2, 2, 2]
        // Row 0: [3, 4, 0, 0] -> norm = 5 -> scaled by 2 => [1.2, 1.6, 0, 0]
        // Row 1: [0, 0, 0, 2] -> norm = 2 -> scaled by 6 => [0, 0, 0, 6]
        let g = Array::from_f32_slice(&[2.0, 6.0], &[2, 1, 1]);
        let v = Array::from_f32_slice(&[3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0], &[2, 2, 2]);
        let w = reconstruct_weight_norm_trailing(&g, &v);
        w.eval();
        let got = w.as_slice::<f32>();
        assert!((got[0] - 1.2).abs() < 1e-5, "{got:?}");
        assert!((got[1] - 1.6).abs() < 1e-5, "{got:?}");
        assert!((got[7] - 6.0).abs() < 1e-5, "{got:?}");
    }

    #[test]
    fn small_stft16_roundtrips_signal() {
        let stft = SmallStft16::new().expect("stft16");
        let n = 640usize;
        let wav: Vec<f32> = (0..n)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 24_000.0).sin() * 0.4)
            .collect();
        let s = Array::from_f32_slice(&wav, &[1, n as i32]);
        let spec = stft.stft(&s);
        spec.eval();
        let re = ops::slice_axis(&spec, 1, 0, N_FREQS);
        let im = ops::slice_axis(&spec, 1, N_FREQS, N_FFT + 2);
        let mag = re.square().add(&im.square()).sqrt();
        // Verify shape and energy preservation (atan2 via CPU for test simplicity).
        re.eval();
        im.eval();
        let phase_vals: Vec<f32> = re
            .as_slice::<f32>()
            .iter()
            .zip(im.as_slice::<f32>())
            .map(|(&r, &i)| i.atan2(r))
            .collect();
        let phase = Array::from_f32_slice(&phase_vals, re.shape());
        let rec = stft.istft(&mag, &phase).expect("istft16");
        rec.eval();
        let got = rec.as_slice::<f32>();
        assert_eq!(got.len(), n);
        let max_err = got[16..n - 16]
            .iter()
            .zip(&wav[16..n - 16])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-3, "max_err={max_err}");
    }
}
