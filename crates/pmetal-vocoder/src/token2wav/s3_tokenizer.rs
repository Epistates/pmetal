//! Native MLX `S3TokenizerV2` 25 Hz discrete speech tokenizer (`speech_tokenizer_v2_25hz.onnx`).
//!
//! Matches `mlx_audio/codec/models/s3/model_v2.py` and `utils.py` with zero
//! ONNXRuntime dependency.

use std::path::Path;

use pmetal_runtime::compat::{Array, Dtype, Param, fast, nn, ops};

use crate::audio::mel_filterbank::{MelConfig, MelNorm, mel_filterbank_values};
use crate::audio::{PadMode, StftConfig, Window, stft, stft_power};
use crate::error::{Result, VocoderError};
use crate::token2wav::onnx::OnnxGraph;

const N_MELS: i32 = 128;
const N_AUDIO_STATE: i32 = 1280;
const N_AUDIO_HEAD: i32 = 20;
const HEAD_DIM: i32 = 64;
const N_AUDIO_LAYER: usize = 6;
const FSMN_KERNEL: i32 = 31;
const MAX_MEL_FRAMES: usize = 3000;
const OVERLAP_FRAMES: usize = 400; // 4 s at 100 Hz
const TOKEN_RATE_HZ: usize = 25;

/// Compute 128-bin Whisper log-mel spectrogram `[128, T]` for `S3TokenizerV2`.
pub fn s3_log_mel_spectrogram(audio_16k: &Array) -> Result<Array> {
    let stft_cfg = StftConfig {
        n_fft: 400,
        hop_length: 160,
        win_length: None,
        center: true,
        pad_mode: PadMode::Reflect,
        window: Window::Hann,
    };
    let spec = stft(&audio_16k.as_dtype(Dtype::Float32), &stft_cfg)?;
    let power = stft_power(&spec)?;
    let fb_vals = mel_filterbank_values(&MelConfig {
        sr: 16_000,
        n_fft: 400,
        n_mels: N_MELS,
        fmin: 0.0,
        fmax: Some(8_000.0),
        htk: false,
        norm: MelNorm::Slaney,
    })
    .map_err(|e| VocoderError::Audio(e.to_string()))?;
    let filters = Array::from_f32_slice(&fb_vals, &[N_MELS, 201]);
    let mel = filters.matmul(&power);
    let log = ops::maximum(&mel, &Array::from_f32(1e-10))
        .log()
        .multiply(&Array::from_f32(std::f32::consts::LOG10_E));
    // Drop the trailing frame to match WhisperFeatureExtractor / s3 utils.
    let t = log.dim(1);
    let log = if t > 1 {
        ops::slice_axis(&log, 1, 0, t - 1)
    } else {
        log
    };
    let top = log.max(None);
    let floor = top.subtract(&Array::from_f32(8.0));
    Ok(ops::maximum(&log, &floor)
        .add(&Array::from_f32(4.0))
        .divide(&Array::from_f32(4.0)))
}

#[derive(Debug)]
struct FsmnAttnBlock {
    attn_ln: nn::LayerNorm,
    query: nn::Linear,
    key: nn::Linear,
    value: nn::Linear,
    out: nn::Linear,
    fsmn_weight: Array, // [1280, 31, 1] for depthwise Conv1d
    mlp_ln: nn::LayerNorm,
    mlp_0: nn::Linear,
    mlp_2: nn::Linear,
}

impl FsmnAttnBlock {
    fn apply_rope(x: &Array, cos: &Array, sin: &Array) -> Array {
        let t = x.dim(1);
        let half = HEAD_DIM / 2;
        let c = ops::slice_axis(cos, 0, 0, t).reshape(&[1, t, 1, HEAD_DIM]);
        let s = ops::slice_axis(sin, 0, 0, t).reshape(&[1, t, 1, HEAD_DIM]);
        let xl = ops::slice_axis(x, -1, 0, half);
        let xr = ops::slice_axis(x, -1, half, HEAD_DIM);
        let rot = ops::concatenate_axis(&[&xr.negative(), &xl], -1);
        x.multiply(&c).add(&rot.multiply(&s))
    }

    fn forward(
        &self,
        x: &Array,
        mask_bias: &Array,
        mask_pad: &Array,
        cos: &Array,
        sin: &Array,
    ) -> Array {
        let (b, t, d) = (x.dim(0), x.dim(1), x.dim(2));
        let h = self.attn_ln.forward(x);
        let q = self
            .query
            .forward(&h)
            .reshape(&[b, t, N_AUDIO_HEAD, HEAD_DIM]);
        let k = self
            .key
            .forward(&h)
            .reshape(&[b, t, N_AUDIO_HEAD, HEAD_DIM]);
        let v = self
            .value
            .forward(&h)
            .reshape(&[b, t, N_AUDIO_HEAD, HEAD_DIM]);

        let q = Self::apply_rope(&q, cos, sin);
        let k = Self::apply_rope(&k, cos, sin);

        // FSMN depthwise conv memory branch on v.
        let v_flat = v.reshape(&[b, t, d]).multiply(mask_pad);
        let left_pad = (FSMN_KERNEL - 1) / 2;
        let right_pad = FSMN_KERNEL - 1 - left_pad;
        let v_pad = ops::pad(
            &v_flat,
            &[(0, 0), (left_pad, right_pad), (0, 0)],
            None,
            None,
        );
        let fsmn = ops::conv1d(&v_pad, &self.fsmn_weight, 1, 0, 1, N_AUDIO_STATE)
            .add(&v_flat)
            .multiply(mask_pad);

        let scale = (HEAD_DIM as f32).powf(-0.5);
        let q_t = q.transpose_axes(&[0, 2, 1, 3]);
        let k_t = k.transpose_axes(&[0, 2, 1, 3]);
        let v_t = v.transpose_axes(&[0, 2, 1, 3]);
        let attn =
            fast::scaled_dot_product_attention_masked(&q_t, &k_t, &v_t, scale, Some(mask_bias))
                .transpose_axes(&[0, 2, 1, 3])
                .reshape(&[b, t, d]);
        let x = x.add(&self.out.forward(&attn)).add(&fsmn);

        let m = self.mlp_ln.forward(&x);
        let m = self.mlp_2.forward(&nn::gelu_erf(&self.mlp_0.forward(&m)));
        x.add(&m)
    }
}

/// Native MLX `S3TokenizerV2` loaded straight from `speech_tokenizer_v2_25hz.onnx`.
#[derive(Debug)]
pub struct S3TokenizerV2 {
    conv1_w: Array,
    conv1_b: Array,
    conv2_w: Array,
    conv2_b: Array,
    blocks: Vec<FsmnAttnBlock>,
    proj_in: nn::Linear,
    rope_cos: Array,
    rope_sin: Array,
}

impl S3TokenizerV2 {
    /// Load weights directly from `speech_tokenizer_v2_25hz.onnx`.
    pub fn load_onnx(path: impl AsRef<Path>) -> Result<Self> {
        let graph = OnnxGraph::load(path)?;
        let find_node =
            |name: &str| {
                graph.nodes.iter().find(|n| n.name == name).ok_or_else(|| {
                    VocoderError::WeightLoad(format!("S3 ONNX missing node `{name}`"))
                })
            };
        let load_linear = |matmul_name: &str, add_name: Option<&str>| -> Result<nn::Linear> {
            let mm = find_node(matmul_name)?;
            let w_name = mm
                .inputs
                .iter()
                .find(|s| graph.initializers.contains_key(*s))
                .ok_or_else(|| {
                    VocoderError::WeightLoad(format!("S3 ONNX `{matmul_name}` missing weight"))
                })?;
            // ONNX MatMul weight is [in, out]; MLX Linear expects [out, in].
            let w = graph.tensor_f32(w_name)?.transpose_axes(&[1, 0]);
            w.eval();
            let b = if let Some(an) = add_name {
                let add = find_node(an)?;
                let b_name = add
                    .inputs
                    .iter()
                    .find(|s| graph.initializers.contains_key(*s))
                    .ok_or_else(|| {
                        VocoderError::WeightLoad(format!("S3 ONNX `{an}` missing bias"))
                    })?;
                let ba = graph.tensor_f32(b_name)?;
                ba.eval();
                Some(ba)
            } else {
                None
            };
            Ok(nn::Linear::from_weight(w, b))
        };
        let load_ln = |ln_name: &str, default_eps: f32| -> Result<nn::LayerNorm> {
            let node = find_node(ln_name)?;
            let eps = node
                .float_attrs
                .get("epsilon")
                .copied()
                .unwrap_or(default_eps);
            let w = graph.tensor_f32(&node.inputs[1])?;
            let b = graph.tensor_f32(&node.inputs[2])?;
            w.eval();
            b.eval();
            let mut ln = nn::LayerNormBuilder::new(w.dim(0)).eps(eps).build()?;
            ln.weight = Param::new(Some(w));
            ln.bias = Param::new(Some(b));
            Ok(ln)
        };
        let load_conv = |conv_name: &str| -> Result<(Array, Option<Array>)> {
            let node = find_node(conv_name)?;
            let w = graph
                .tensor_f32(&node.inputs[1])?
                .transpose_axes(&[0, 2, 1]);
            w.eval();
            let b = if node.inputs.len() > 2 && graph.initializers.contains_key(&node.inputs[2]) {
                let ba = graph.tensor_f32(&node.inputs[2])?;
                ba.eval();
                Some(ba)
            } else {
                None
            };
            Ok((w, b))
        };

        let (conv1_w, conv1_b) = load_conv("/conv1/Conv")?;
        let (conv2_w, conv2_b) = load_conv("/conv2/Conv")?;
        let conv1_b =
            conv1_b.ok_or_else(|| VocoderError::WeightLoad("S3 conv1 bias missing".into()))?;
        let conv2_b =
            conv2_b.ok_or_else(|| VocoderError::WeightLoad("S3 conv2 bias missing".into()))?;

        let mut blocks = Vec::with_capacity(N_AUDIO_LAYER);
        for i in 0..N_AUDIO_LAYER {
            let p = format!("/blocks.{i}");
            let (fsmn_weight, _) = load_conv(&format!("{p}/attn/fsmn_block/Conv"))?;
            blocks.push(FsmnAttnBlock {
                attn_ln: load_ln(&format!("{p}/attn_ln/LayerNormalization"), 1e-6)?,
                query: load_linear(
                    &format!("{p}/attn/query/MatMul"),
                    Some(&format!("{p}/attn/query/Add")),
                )?,
                key: load_linear(&format!("{p}/attn/key/MatMul"), None)?,
                value: load_linear(
                    &format!("{p}/attn/value/MatMul"),
                    Some(&format!("{p}/attn/value/Add")),
                )?,
                out: load_linear(
                    &format!("{p}/attn/out/MatMul"),
                    Some(&format!("{p}/attn/out/Add")),
                )?,
                fsmn_weight,
                mlp_ln: load_ln(&format!("{p}/mlp_ln/LayerNormalization"), 1e-5)?,
                mlp_0: load_linear(
                    &format!("{p}/mlp/mlp.0/MatMul"),
                    Some(&format!("{p}/mlp/mlp.0/Add")),
                )?,
                mlp_2: load_linear(
                    &format!("{p}/mlp/mlp.2/MatMul"),
                    Some(&format!("{p}/mlp/mlp.2/Add")),
                )?,
            });
        }

        let proj_in = load_linear(
            "/quantizer/project_in/MatMul",
            Some("/quantizer/project_in/Add"),
        )?;
        let (rope_cos, rope_sin) = precompute_rope(HEAD_DIM as usize, 2048, 10_000.0);
        rope_cos.eval();
        rope_sin.eval();

        Ok(Self {
            conv1_w,
            conv1_b,
            conv2_w,
            conv2_b,
            blocks,
            proj_in,
            rope_cos,
            rope_sin,
        })
    }

    fn encode_segment(&self, mel_128_t: &Array, mel_len: usize) -> Result<Vec<u32>> {
        let t_in = mel_128_t.dim(1) as usize;
        let x0 = ops::expand_dims(&mel_128_t.transpose_axes(&[1, 0]), 0); // [1, T, 128]
        let m0 = make_non_pad_mask(mel_len, t_in);
        let x1 = nn::gelu_erf(
            &ops::conv1d(&x0.multiply(&m0), &self.conv1_w, 2, 1, 1, 1).add(&self.conv1_b),
        );
        let len1 = (mel_len + 2 - 2 - 1) / 2 + 1;
        let t1 = x1.dim(1) as usize;
        let m1 = make_non_pad_mask(len1, t1);
        let mut x = nn::gelu_erf(
            &ops::conv1d(&x1.multiply(&m1), &self.conv2_w, 2, 1, 1, 1).add(&self.conv2_b),
        );
        let len2 = (len1 + 2 - 2 - 1) / 2 + 1;
        let t2 = x.dim(1) as usize;
        let mask_pad = make_non_pad_mask(len2, t2);
        let mask_bias = mask_pad
            .subtract(&Array::from_f32(1.0))
            .negative()
            .multiply(&Array::from_f32(-1.0e10))
            .reshape(&[1, 1, 1, t2 as i32]);

        for block in &self.blocks {
            x = block.forward(&x, &mask_bias, &mask_pad, &self.rope_cos, &self.rope_sin);
        }

        // FSQ quantization: 8 dims, 3 levels -> base-3 token in [0, 6561).
        let h = ops::tanh(&self.proj_in.forward(&x)).multiply(&Array::from_f32(0.999_f32));
        let q = ops::round(&h).add(&Array::from_f32(1.0));
        q.eval();
        let q_vals = q.as_slice::<f32>();
        let powers: [u32; 8] = [1, 3, 9, 27, 81, 243, 729, 2187];
        let mut out = Vec::with_capacity(len2);
        for t in 0..len2 {
            let mut idx = 0u32;
            for (d, &pow) in powers.iter().enumerate() {
                let digit = q_vals[t * 8 + d].round().clamp(0.0, 2.0) as u32;
                idx += digit * pow;
            }
            out.push(idx);
        }
        Ok(out)
    }

    /// Tokenize a mono 16 kHz waveform `[samples]` into 25 Hz S3 discrete codes (`0..6561`).
    pub fn tokenize_waveform(&self, audio_16k: &Array) -> Result<Vec<u32>> {
        let mel = s3_log_mel_spectrogram(audio_16k)?;
        let total = mel.dim(1) as usize;
        if total == 0 {
            return Ok(Vec::new());
        }
        if total <= MAX_MEL_FRAMES {
            return self.encode_segment(&mel, total);
        }
        let stride = MAX_MEL_FRAMES - OVERLAP_FRAMES;
        let mut segments = Vec::new();
        let mut start = 0usize;
        while start < total {
            let end = (start + MAX_MEL_FRAMES).min(total);
            let seg_len = end - start;
            let mut seg = ops::slice_axis(&mel, 1, start as i32, end as i32);
            if seg_len < MAX_MEL_FRAMES {
                seg = ops::pad(
                    &seg,
                    &[(0, 0), (0, (MAX_MEL_FRAMES - seg_len) as i32)],
                    None,
                    None,
                );
            }
            segments.push(self.encode_segment(&seg, seg_len)?);
            if end == total {
                break;
            }
            start += stride;
        }
        let overlap_tokens = (OVERLAP_FRAMES / 100 / 2) * TOKEN_RATE_HZ;
        let mut merged = Vec::new();
        for (i, seg) in segments.iter().enumerate() {
            let left = if i == 0 {
                0
            } else {
                overlap_tokens.min(seg.len())
            };
            let right = if i + 1 == segments.len() {
                seg.len()
            } else {
                seg.len().saturating_sub(overlap_tokens)
            };
            if left < right {
                merged.extend_from_slice(&seg[left..right]);
            }
        }
        Ok(merged)
    }
}

fn make_non_pad_mask(valid_len: usize, max_len: usize) -> Array {
    let mut m = vec![0.0f32; max_len];
    for slot in m.iter_mut().take(valid_len.min(max_len)) {
        *slot = 1.0;
    }
    Array::from_f32_slice(&m, &[1, max_len as i32, 1])
}

fn precompute_rope(dim: usize, end: usize, theta: f32) -> (Array, Array) {
    let half = dim / 2;
    let freqs: Vec<f32> = (0..half)
        .map(|i| 1.0 / theta.powf((2 * i) as f32 / dim as f32))
        .collect();
    let mut cos = Vec::with_capacity(end * dim);
    let mut sin = Vec::with_capacity(end * dim);
    for t in 0..end {
        for &f in &freqs {
            cos.push((t as f32 * f).cos());
        }
        for &f in &freqs {
            cos.push((t as f32 * f).cos());
        }
        for &f in &freqs {
            sin.push((t as f32 * f).sin());
        }
        for &f in &freqs {
            sin.push((t as f32 * f).sin());
        }
    }
    (
        Array::from_f32_slice(&cos, &[end as i32, dim as i32]),
        Array::from_f32_slice(&sin, &[end as i32, dim as i32]),
    )
}
