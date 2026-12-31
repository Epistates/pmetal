//! Native MLX `StepAudio2CAMPPlus` speaker embedding encoder (`campplus.onnx`).
//!
//! Matches `mlx_audio/codec/models/stepaudio2/speaker.py`, `convert.py`, and
//! `kaldi_fbank` from `mlx_audio/tts/models/chatterbox/s3gen/xvector.py`.

use std::collections::HashMap;
use std::path::Path;

use pmetal_runtime::compat::{Array, Dtype, fft, nn, ops};

use crate::audio::mel_filterbank::{MelConfig, MelNorm, mel_filterbank_values};
use crate::error::{Result, VocoderError};
use crate::token2wav::onnx::OnnxGraph;

const BN_EPS: f32 = 1e-5;

/// Compute 80-bin Kaldi log-mel filterbank features from a mono 16 kHz waveform `[samples]`,
/// returning `[frames, num_mel_bins]` float32 after per-utterance mean normalization.
pub fn kaldi_fbank(audio_16k: &Array, num_mel_bins: usize) -> Result<Array> {
    let audio = if audio_16k.ndim() > 1 {
        audio_16k.reshape(&[-1])
    } else {
        audio_16k.clone()
    }
    .as_dtype(Dtype::Float32);
    audio.eval();
    let samples = audio.as_slice::<f32>();

    let sample_rate = 16_000i32;
    let win_len = 400usize; // 25 ms
    let hop_len = 160usize; // 10 ms
    let n_fft = 512usize;

    let num_frames = if samples.len() >= win_len {
        (samples.len() - win_len) / hop_len + 1
    } else {
        1
    };

    // Povey window: hann^0.85 with symmetric (size - 1) denominator.
    let window: Vec<f32> = (0..win_len)
        .map(|n| {
            let hann =
                0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / (win_len - 1) as f64).cos();
            hann.max(0.0).powf(0.85) as f32
        })
        .collect();

    let mut frames = vec![0.0f32; num_frames * n_fft];
    let preemph = 0.97f32;
    for f in 0..num_frames {
        let start = f * hop_len;
        let row = &mut frames[f * n_fft..f * n_fft + win_len];
        let mut sum = 0.0f32;
        for (i, slot) in row.iter_mut().enumerate() {
            let s = samples.get(start + i).copied().unwrap_or(0.0);
            *slot = s;
            sum += s;
        }
        let mean = sum / win_len as f32;
        for slot in row.iter_mut() {
            *slot -= mean;
        }
        for i in (1..win_len).rev() {
            row[i] -= preemph * row[i - 1];
        }
        for (slot, &w) in row.iter_mut().zip(&window) {
            *slot *= w;
        }
    }

    let frames_arr = Array::from_f32_slice(&frames, &[num_frames as i32, n_fft as i32]);
    let spec = fft::rfft(&frames_arr, Some(n_fft as i32), -1);
    let mag = spec.abs_val();
    let power = mag.multiply(&mag);

    let fb_vals = mel_filterbank_values(&MelConfig {
        sr: sample_rate,
        n_fft: n_fft as i32,
        n_mels: num_mel_bins as i32,
        fmin: 20.0,
        fmax: Some(sample_rate as f32 / 2.0),
        htk: true,
        norm: MelNorm::None,
    })
    .map_err(|e| VocoderError::Audio(e.to_string()))?;
    let n_freqs = (n_fft / 2 + 1) as i32;
    let filters = Array::from_f32_slice(&fb_vals, &[num_mel_bins as i32, n_freqs]);
    let mel = power.matmul(&filters.transpose_axes(&[1, 0]));
    let fbank = ops::maximum(&mel, &Array::from_f32(1.192_092_9e-7)).log();
    let mean = ops::mean_axis(&fbank, 0, true);
    Ok(fbank.subtract(&mean))
}

#[derive(Debug)]
struct BatchNormInfer {
    weight: Option<Array>,
    bias: Option<Array>,
    running_mean: Array,
    running_var: Array,
    eps: f32,
}

impl BatchNormInfer {
    /// Apply inference BatchNorm on channels-last tensor `[..., C]`.
    fn forward(&self, x: &Array) -> Array {
        let inv_std = self.running_var.add(&Array::from_f32(self.eps)).sqrt();
        let mut y = x.subtract(&self.running_mean).divide(&inv_std);
        if let Some(w) = &self.weight {
            y = y.multiply(w);
        }
        if let Some(b) = &self.bias {
            y = y.add(b);
        }
        y
    }
}

#[derive(Debug)]
struct Conv1dPlain {
    weight: Array, // [out, kernel, in]
    bias: Option<Array>,
    stride: i32,
    padding: i32,
    dilation: i32,
}

impl Conv1dPlain {
    /// Input `[B, C, T]` -> output `[B, C_out, T_out]`.
    fn forward_nct(&self, x: &Array) -> Array {
        let x_ntc = x.transpose_axes(&[0, 2, 1]);
        let y_ntc = self.forward_ntc(&x_ntc);
        y_ntc.transpose_axes(&[0, 2, 1])
    }

    /// Input `[B, T, C]` -> output `[B, T_out, C_out]`.
    fn forward_ntc(&self, x: &Array) -> Array {
        let y = ops::conv1d(x, &self.weight, self.stride, self.padding, self.dilation, 1);
        match &self.bias {
            Some(b) => y.add(b),
            None => y,
        }
    }
}

#[derive(Debug)]
struct Conv2dPlain {
    weight: Array, // [out, kh, kw, in]
    bias: Option<Array>,
    stride: (i32, i32),
    padding: (i32, i32),
}

impl Conv2dPlain {
    /// Input `[B, H, W, C]` -> output `[B, H', W', C_out]`.
    fn forward_nhwc(&self, x: &Array) -> Array {
        let y = x.conv2d(
            &self.weight,
            self.stride.0,
            self.stride.1,
            self.padding.0,
            self.padding.1,
            1,
            1,
            1,
        );
        match &self.bias {
            Some(b) => y.add(b),
            None => y,
        }
    }
}

#[derive(Debug)]
struct FusedBasicResBlock {
    conv1: Conv2dPlain,
    conv2: Conv2dPlain,
    shortcut: Option<Conv2dPlain>,
}

impl FusedBasicResBlock {
    fn forward(&self, x: &Array) -> Array {
        let mut out = nn::relu(&self.conv1.forward_nhwc(x));
        out = self.conv2.forward_nhwc(&out);
        let skip = match &self.shortcut {
            Some(s) => s.forward_nhwc(x),
            None => x.clone(),
        };
        nn::relu(&out.add(&skip))
    }
}

#[derive(Debug)]
struct FusedFcm {
    conv1: Conv2dPlain,
    layer1: [FusedBasicResBlock; 2],
    layer2: [FusedBasicResBlock; 2],
    conv2: Conv2dPlain,
}

impl FusedFcm {
    /// Input `[B, F=80, T]` -> output `[B, 320, T]`.
    fn forward(&self, x: &Array) -> Array {
        let x4 = ops::expand_dims(x, -1); // [B, F, T, 1]
        let mut out = nn::relu(&self.conv1.forward_nhwc(&x4));
        for b in &self.layer1 {
            out = b.forward(&out);
        }
        for b in &self.layer2 {
            out = b.forward(&out);
        }
        out = nn::relu(&self.conv2.forward_nhwc(&out));
        let (b, h, w, c) = (out.dim(0), out.dim(1), out.dim(2), out.dim(3));
        out.transpose_axes(&[0, 3, 1, 2]).reshape(&[b, c * h, w])
    }
}

#[derive(Debug)]
struct FusedCamLayer {
    linear_local: Conv1dPlain,
    linear1: Conv1dPlain,
    linear2: Conv1dPlain,
}

impl FusedCamLayer {
    fn seg_pooling_avg(x: &Array, seg_len: i32) -> Array {
        let (b, c, length) = (x.dim(0), x.dim(1), x.dim(2));
        let segments = (length + seg_len - 1) / seg_len;
        let pad_len = segments * seg_len - length;
        let padded = if pad_len > 0 {
            ops::pad(x, &[(0, 0), (0, 0), (0, pad_len)], None, None)
        } else {
            x.clone()
        };
        let sums = padded
            .reshape(&[b, c, segments, seg_len])
            .sum_axis(-1, false);
        let starts = ops::arange(segments, Dtype::Int32).multiply(&Array::from_i32(seg_len));
        let rem = Array::from_i32(length).subtract(&starts);
        let counts = ops::minimum(&Array::from_i32(seg_len), &rem)
            .as_dtype(x.dtype())
            .reshape(&[1, 1, segments]);
        let pooled = sums.divide(&counts);
        let rep = ops::repeat_axis(pooled, seg_len, -1);
        ops::slice_axis(&rep, -1, 0, length)
    }

    /// Input `[B, C, T]` -> output `[B, out_C, T]`.
    fn forward(&self, x: &Array) -> Array {
        let y = self.linear_local.forward_nct(x);
        let global_ctx = ops::mean_axis(x, -1, true);
        let seg_ctx = Self::seg_pooling_avg(x, 100);
        let ctx = global_ctx.add(&seg_ctx);
        let ctx = nn::relu(&self.linear1.forward_nct(&ctx));
        let gate = nn::sigmoid(&self.linear2.forward_nct(&ctx));
        y.multiply(&gate)
    }
}

#[derive(Debug)]
struct FusedCamDenseTdnnLayer {
    bn1: BatchNormInfer,
    linear1: Conv1dPlain,
    cam_layer: FusedCamLayer,
}

impl FusedCamDenseTdnnLayer {
    fn forward(&self, x: &Array) -> Array {
        let mut h = x.transpose_axes(&[0, 2, 1]);
        h = nn::relu(&self.bn1.forward(&h));
        h = nn::relu(&self.linear1.forward_ntc(&h));
        let h_nct = h.transpose_axes(&[0, 2, 1]);
        self.cam_layer.forward(&h_nct)
    }
}

#[derive(Debug)]
struct FusedCamDenseTdnnBlock {
    layers: Vec<FusedCamDenseTdnnLayer>,
}

impl FusedCamDenseTdnnBlock {
    fn forward(&self, mut x: Array) -> Array {
        for layer in &self.layers {
            let y = layer.forward(&x);
            x = ops::concatenate_axis(&[&x, &y], 1);
        }
        x
    }
}

#[derive(Debug)]
struct FusedTransitLayer {
    bn: BatchNormInfer,
    linear: Conv1dPlain,
}

impl FusedTransitLayer {
    fn forward(&self, x: &Array) -> Array {
        let h = nn::relu(&self.bn.forward(&x.transpose_axes(&[0, 2, 1])));
        self.linear.forward_ntc(&h).transpose_axes(&[0, 2, 1])
    }
}

/// Native MLX port of `StepAudio2CAMPPlus` matching `campplus.onnx`.
#[derive(Debug)]
pub struct StepAudio2CampPlus {
    head: FusedFcm,
    tdnn: Conv1dPlain,
    blocks: Vec<FusedCamDenseTdnnBlock>,
    transits: Vec<FusedTransitLayer>,
    dense_linear: Conv1dPlain,
    dense_bn: BatchNormInfer,
}

impl StepAudio2CampPlus {
    /// Load CAMPPlus speaker encoder directly from `campplus.onnx`.
    pub fn load_onnx(path: impl AsRef<Path>) -> Result<Self> {
        let graph = OnnxGraph::load(path)?;
        let mut map: HashMap<String, Array> = HashMap::new();

        for node in &graph.nodes {
            if node.op_type == "Conv" {
                let Some(base) = conv_node_to_key(&node.name) else {
                    continue;
                };
                let vals: Vec<Array> = node
                    .inputs
                    .iter()
                    .skip(1)
                    .filter_map(|name| graph.initializers.get(name))
                    .map(|t| t.to_f32_array())
                    .collect::<Result<Vec<_>>>()?;
                let Some(mut w) = vals.first().cloned() else {
                    continue;
                };
                if w.ndim() == 4 {
                    w = w.transpose_axes(&[0, 2, 3, 1]); // OIHW -> OHWI
                } else if w.ndim() == 3 {
                    w = w.transpose_axes(&[0, 2, 1]); // OIK -> OKI
                }
                map.insert(format!("{base}.weight"), w);
                if let Some(b) = vals.get(1) {
                    map.insert(format!("{base}.bias"), b.clone());
                }
            } else if node.op_type == "BatchNormalization" {
                let Some(base) = bn_node_to_key(&node.name) else {
                    continue;
                };
                for (inp, suffix) in node.inputs.iter().skip(1).zip([
                    "weight",
                    "bias",
                    "running_mean",
                    "running_var",
                ]) {
                    if let Some(t) = graph.initializers.get(inp) {
                        map.insert(format!("{base}.{suffix}"), t.to_f32_array()?);
                    }
                }
            }
        }

        // Fallback mapping for named initializers not consumed via node names.
        for (k, t) in &graph.initializers {
            let mapped = map_campplus_key(k);
            if let std::collections::hash_map::Entry::Vacant(e) = map.entry(mapped) {
                let mut v = t.to_f32_array()?;
                if e.key().ends_with(".weight") {
                    if v.ndim() == 4 {
                        v = v.transpose_axes(&[0, 2, 3, 1]);
                    } else if v.ndim() == 3 {
                        v = v.transpose_axes(&[0, 2, 1]);
                    }
                }
                e.insert(v);
            }
        }

        Self::from_map(&mut map)
    }

    fn take(map: &mut HashMap<String, Array>, key: &str) -> Result<Array> {
        let arr = map
            .remove(key)
            .ok_or_else(|| VocoderError::WeightLoad(format!("CAMPPlus missing `{key}`")))?;
        arr.eval();
        Ok(arr)
    }

    fn take_conv2d(
        map: &mut HashMap<String, Array>,
        prefix: &str,
        stride: (i32, i32),
        padding: (i32, i32),
    ) -> Result<Conv2dPlain> {
        let weight = Self::take(map, &format!("{prefix}.weight"))?;
        let bias = map.remove(&format!("{prefix}.bias"));
        if let Some(b) = &bias {
            b.eval();
        }
        Ok(Conv2dPlain {
            weight,
            bias,
            stride,
            padding,
        })
    }

    fn take_conv1d(
        map: &mut HashMap<String, Array>,
        prefix: &str,
        stride: i32,
        padding: i32,
        dilation: i32,
        has_bias: bool,
    ) -> Result<Conv1dPlain> {
        let weight = Self::take(map, &format!("{prefix}.weight"))?;
        let bias = if has_bias {
            Some(Self::take(map, &format!("{prefix}.bias"))?)
        } else {
            map.remove(&format!("{prefix}.bias"));
            None
        };
        Ok(Conv1dPlain {
            weight,
            bias,
            stride,
            padding,
            dilation,
        })
    }

    fn take_bn(
        map: &mut HashMap<String, Array>,
        prefix: &str,
        affine: bool,
    ) -> Result<BatchNormInfer> {
        let weight = if affine {
            Some(Self::take(map, &format!("{prefix}.weight"))?)
        } else {
            None
        };
        let bias = if affine {
            Some(Self::take(map, &format!("{prefix}.bias"))?)
        } else {
            None
        };
        let running_mean = Self::take(map, &format!("{prefix}.running_mean"))?;
        let running_var = Self::take(map, &format!("{prefix}.running_var"))?;
        Ok(BatchNormInfer {
            weight,
            bias,
            running_mean,
            running_var,
            eps: BN_EPS,
        })
    }

    fn take_res_block(
        map: &mut HashMap<String, Array>,
        prefix: &str,
        stride: i32,
    ) -> Result<FusedBasicResBlock> {
        let shortcut = if stride != 1 {
            Some(Self::take_conv2d(
                map,
                &format!("{prefix}.shortcut.0"),
                (stride, 1),
                (0, 0),
            )?)
        } else {
            None
        };
        Ok(FusedBasicResBlock {
            conv1: Self::take_conv2d(map, &format!("{prefix}.conv1"), (stride, 1), (1, 1))?,
            conv2: Self::take_conv2d(map, &format!("{prefix}.conv2"), (1, 1), (1, 1))?,
            shortcut,
        })
    }

    fn from_map(map: &mut HashMap<String, Array>) -> Result<Self> {
        let head = FusedFcm {
            conv1: Self::take_conv2d(map, "head.conv1", (1, 1), (1, 1))?,
            layer1: [
                Self::take_res_block(map, "head.layer1.0", 2)?,
                Self::take_res_block(map, "head.layer1.1", 1)?,
            ],
            layer2: [
                Self::take_res_block(map, "head.layer2.0", 2)?,
                Self::take_res_block(map, "head.layer2.1", 1)?,
            ],
            conv2: Self::take_conv2d(map, "head.conv2", (2, 1), (1, 1))?,
        };
        let tdnn = Self::take_conv1d(map, "tdnn.linear", 2, 2, 1, true)?;

        let specs = [(12usize, 1i32), (24usize, 2i32), (16usize, 2i32)];
        let mut blocks = Vec::with_capacity(specs.len());
        let mut transits = Vec::with_capacity(specs.len());
        for (bi, &(num_layers, dilation)) in specs.iter().enumerate() {
            let mut layers = Vec::with_capacity(num_layers);
            for li in 0..num_layers {
                let p = format!("blocks.{bi}.layers.{li}");
                let bn1 = Self::take_bn(map, &format!("{p}.nonlinear1.0"), true)?;
                let linear1 = Self::take_conv1d(map, &format!("{p}.linear1"), 1, 0, 1, true)?;
                let cam_layer = FusedCamLayer {
                    linear_local: Self::take_conv1d(
                        map,
                        &format!("{p}.cam_layer.linear_local"),
                        1,
                        dilation,
                        dilation,
                        false,
                    )?,
                    linear1: Self::take_conv1d(
                        map,
                        &format!("{p}.cam_layer.linear1"),
                        1,
                        0,
                        1,
                        true,
                    )?,
                    linear2: Self::take_conv1d(
                        map,
                        &format!("{p}.cam_layer.linear2"),
                        1,
                        0,
                        1,
                        true,
                    )?,
                };
                layers.push(FusedCamDenseTdnnLayer {
                    bn1,
                    linear1,
                    cam_layer,
                });
            }
            blocks.push(FusedCamDenseTdnnBlock { layers });

            let tp = format!("transits.{bi}");
            // ONNX folded out_nonlinear BatchNorm into transit3.linear (index 2).
            let transit_bias = bi == specs.len() - 1;
            transits.push(FusedTransitLayer {
                bn: Self::take_bn(map, &format!("{tp}.nonlinear.0"), true)?,
                linear: Self::take_conv1d(map, &format!("{tp}.linear"), 1, 0, 1, transit_bias)?,
            });
        }

        let dense_linear = Self::take_conv1d(map, "dense.linear", 1, 0, 1, false)?;
        let dense_bn = Self::take_bn(map, "dense.nonlinear.0", false)?;
        Ok(Self {
            head,
            tdnn,
            blocks,
            transits,
            dense_linear,
            dense_bn,
        })
    }

    /// Forward on Kaldi fbank features `[B, T, 80]` -> speaker embedding `[B, 192]`.
    pub fn forward(&self, fbank: &Array) -> Result<Array> {
        let mut x = fbank.transpose_axes(&[0, 2, 1]); // [B, 80, T]
        x = self.head.forward(&x);
        x = nn::relu(&self.tdnn.forward_nct(&x));
        for (block, transit) in self.blocks.iter().zip(&self.transits) {
            x = block.forward(x);
            x = transit.forward(&x);
        }
        x = nn::relu(&x);
        let length = x.dim(2);
        if length < 2 {
            return Err(VocoderError::Audio(
                "CAMPPlus requires at least 2 temporal frames".into(),
            ));
        }
        let mean = ops::mean_axis(&x, -1, false);
        let centered = x.subtract(&ops::expand_dims(&mean, -1));
        let var = ops::mean_axis(&centered.square(), -1, false)
            .multiply(&Array::from_f32(length as f32 / (length - 1) as f32));
        let std = ops::maximum(&var, &Array::from_f32(0.0)).sqrt();
        let stats = ops::concatenate_axis(&[&mean, &std], -1); // [B, 1024]
        let stats_3d = ops::expand_dims(&stats, 1); // [B, 1, 1024]
        let emb = self.dense_linear.forward_ntc(&stats_3d).squeeze_axes(&[1]);
        let out = self.dense_bn.forward(&emb);
        out.eval();
        Ok(out)
    }

    /// Extract a `[1, 192]` speaker embedding from a mono 16 kHz waveform `[samples]`.
    pub fn extract_embedding(&self, audio_16k: &Array) -> Result<Array> {
        let fbank = kaldi_fbank(audio_16k, 80)?;
        let batched = ops::expand_dims(&fbank, 0);
        self.forward(&batched)
    }
}

fn map_campplus_key(raw: &str) -> String {
    let mut k = raw.to_string();
    if let Some(rest) = k.strip_prefix("xvector.block")
        && let Some((blk_s, after_blk)) = rest.split_once(".tdnnd")
        && let Some((lay_s, tail)) = after_blk.split_once('.')
        && let (Ok(blk), Ok(lay)) = (blk_s.parse::<usize>(), lay_s.parse::<usize>())
    {
        k = format!("blocks.{}.layers.{}.{}", blk - 1, lay - 1, tail);
    } else if let Some(rest) = k.strip_prefix("xvector.transit")
        && let Some((t_s, tail)) = rest.split_once('.')
        && let Ok(t) = t_s.parse::<usize>()
    {
        k = format!("transits.{}.{}", t - 1, tail);
    }
    k = k.replace("xvector.tdnn.", "tdnn.");
    k = k.replace("xvector.dense.", "dense.");
    k = k.replace(".nonlinear1.batchnorm.", ".nonlinear1.0.");
    k = k.replace(".nonlinear.batchnorm.", ".nonlinear.0.");
    k
}

fn conv_node_to_key(node_name: &str) -> Option<String> {
    let name = node_name.trim_matches('/');
    let body = name.strip_suffix("/Conv")?;
    let parts: Vec<&str> = body.split('/').collect();
    if parts.len() < 2 {
        return None;
    }
    if parts[0] == "head" {
        if matches!(parts[1], "conv1" | "conv2") {
            return Some(format!("head.{}", parts[1]));
        }
        if matches!(parts[1], "layer1" | "layer2") && parts.len() >= 4 {
            let layer = parts[2].split('.').next_back()?;
            if parts[3] == "shortcut" {
                return Some(format!("head.{}.{}.shortcut.0", parts[1], layer));
            }
            return Some(format!("head.{}.{}.{}", parts[1], layer, parts[3]));
        }
    } else if parts[0] == "xvector" {
        if parts[1] == "tdnn" && parts.get(2) == Some(&"linear") {
            return Some("tdnn.linear".into());
        }
        if let Some(bs) = parts[1].strip_prefix("block")
            && let Some(ls) = parts.get(2).and_then(|s| s.strip_prefix("tdnnd"))
            && let (Ok(b), Ok(l)) = (bs.parse::<usize>(), ls.parse::<usize>())
        {
            let rest = parts[3..].join(".");
            return Some(format!("blocks.{}.layers.{}.{}", b - 1, l - 1, rest));
        }
        if let Some(ts) = parts[1].strip_prefix("transit")
            && parts.get(2) == Some(&"linear")
            && let Ok(t) = ts.parse::<usize>()
        {
            return Some(format!("transits.{}.linear", t - 1));
        }
        if parts[1] == "dense" && parts.get(2) == Some(&"linear") {
            return Some("dense.linear".into());
        }
    }
    None
}

fn bn_node_to_key(node_name: &str) -> Option<String> {
    let name = node_name.trim_matches('/');
    let body = name.strip_suffix("/BatchNormalization")?;
    let parts: Vec<&str> = body.split('/').collect();
    if parts.first() != Some(&"xvector") || parts.len() < 2 {
        return None;
    }
    if let Some(bs) = parts[1].strip_prefix("block")
        && let Some(ls) = parts.get(2).and_then(|s| s.strip_prefix("tdnnd"))
        && let (Ok(b), Ok(l)) = (bs.parse::<usize>(), ls.parse::<usize>())
    {
        return Some(format!("blocks.{}.layers.{}.nonlinear1.0", b - 1, l - 1));
    }
    if let Some(ts) = parts[1].strip_prefix("transit")
        && let Ok(t) = ts.parse::<usize>()
    {
        return Some(format!("transits.{}.nonlinear.0", t - 1));
    }
    if parts[1] == "dense" {
        return Some("dense.nonlinear.0".into());
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kaldi_fbank_produces_expected_mean_zero_shape() {
        let wav: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 16_000.0).sin() * 0.2)
            .collect();
        let arr = Array::from_f32_slice(&wav, &[16_000]);
        let fbank = kaldi_fbank(&arr, 80).expect("kaldi_fbank");
        fbank.eval();
        // (16000 - 400) / 160 + 1 = 98 frames.
        assert_eq!(fbank.shape(), &[98, 80]);
        let mean = ops::mean_axis(&fbank, 0, false);
        mean.eval();
        assert!(mean.as_slice::<f32>().iter().all(|v| v.abs() < 1e-4));
        assert!(fbank.as_slice::<f32>().iter().all(|v| v.is_finite()));
    }
}
