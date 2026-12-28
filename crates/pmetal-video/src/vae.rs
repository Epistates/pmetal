//! Causal 3D Video VAE (`AutoencoderKLWan`) in native MLX `NDHWC` layout.
//!
//! Supports both **Wan2.2-VAE** (`z_dim = 48`, `16x16x4` compression,
//! `is_residual = true` with `AvgDown3D` / `DupUp3D`, spatial `patch_size = 2`)
//! and **Wan2.1-VAE** (`z_dim = 16`, `8x8x4` compression, `is_residual = false`).
//!
//! Frames are decoded causally in latent chunks (`1` latent frame per step)
//! using `CausalCacheSlot` buffers so memory stays bounded regardless of clip
//! duration, with optional spatial tiling.

use std::collections::HashMap;
use std::path::Path;

use pmetal_image::weights::{
    cast_if_needed, ensure_all_consumed, expect_shape, load_component_tensors, take_opt_tensor,
    take_tensor,
};
use pmetal_runtime::compat::{Array, Dtype, ops};
use pmetal_runtime::inline_array::{PadMode, clear_cache};

use crate::config::WanVaeConfig;
use crate::error::{Result, VideoError};

fn slice_axis(arr: &Array, axis: usize, start: i32, stop: i32) -> Array {
    let shape = arr.shape();
    let mut starts = vec![0i32; shape.len()];
    let mut stops = shape.to_vec();
    starts[axis] = start;
    stops[axis] = stop;
    arr.slice(&starts, &stops)
}

const VAE_RMS_EPS: f32 = 1e-12;
const CACHE_T: i32 = 2;

#[derive(Clone, Default)]
enum CausalCacheSlot {
    #[default]
    Empty,
    SkipFirstRep,
    Frames(Array),
}

/// NDHWC / NHWC `WanRMS_norm`: `x / sqrt(mean(x^2, axis=-1) + eps) * gamma`.
struct WanRmsNorm {
    gamma: Array,
}

impl WanRmsNorm {
    fn load(
        tensors: &mut HashMap<String, Array>,
        prefix: &str,
        channels: usize,
        dtype: Dtype,
    ) -> Result<Self> {
        let key = format!("{prefix}.gamma");
        let w = take_tensor(tensors, &key)?;
        let total: i32 = w.shape().iter().product();
        if total != channels as i32 || w.dim(0) != channels as i32 {
            return Err(VideoError::WeightLoad(format!(
                "tensor '{key}' has shape {:?}, expected leading channel dim {channels}",
                w.shape()
            )));
        }
        let gamma = cast_if_needed(w.reshape(&[channels as i32]), dtype);
        gamma.eval();
        Ok(Self { gamma })
    }

    fn forward(&self, x: &Array) -> Array {
        let in_dtype = x.dtype();
        let x_f32 = cast_if_needed(x.clone(), Dtype::Float32);
        let rms = x_f32
            .square()
            .mean_axis(-1, true)
            .add(&Array::from_f32(VAE_RMS_EPS))
            .sqrt();
        let norm = cast_if_needed(x_f32.divide(&rms), in_dtype);
        norm.multiply(&self.gamma)
    }
}

/// Causal 3D convolution operating natively on `[B, T, H, W, C]` (`NDHWC`).
struct WanCausalConv3d {
    weight: Array,
    bias: Option<Array>,
    stride: [i32; 3],
    left_t_pad: i32,
    pad_h: i32,
    pad_w: i32,
}

impl WanCausalConv3d {
    #[allow(clippy::too_many_arguments)]
    fn load(
        tensors: &mut HashMap<String, Array>,
        prefix: &str,
        out_c: usize,
        in_c: usize,
        kernel: [usize; 3],
        stride: [i32; 3],
        padding: [i32; 3],
        dtype: Dtype,
    ) -> Result<Self> {
        let w_key = format!("{prefix}.weight");
        let raw_w = take_tensor(tensors, &w_key)?;
        expect_shape(
            &raw_w,
            &[
                out_c as i32,
                in_c as i32,
                kernel[0] as i32,
                kernel[1] as i32,
                kernel[2] as i32,
            ],
            &w_key,
        )?;
        // PyTorch OIDHW -> MLX conv3d ODHWI
        let weight = cast_if_needed(raw_w.transpose_axes(&[0, 2, 3, 4, 1]), dtype);
        weight.eval();

        let bias = if let Some(b) = take_opt_tensor(tensors, &format!("{prefix}.bias")) {
            expect_shape(&b, &[out_c as i32], &format!("{prefix}.bias"))?;
            let b = cast_if_needed(b.reshape(&[1, 1, 1, 1, out_c as i32]), dtype);
            b.eval();
            Some(b)
        } else {
            None
        };

        Ok(Self {
            weight,
            bias,
            stride,
            left_t_pad: 2 * padding[0],
            pad_h: padding[1],
            pad_w: padding[2],
        })
    }

    fn forward_raw(&self, x: &Array, cache_x: Option<&Array>) -> Array {
        let mut x = x.clone();
        let mut t_pad = self.left_t_pad;
        if let Some(cx) = cache_x
            && t_pad > 0
        {
            let cx_len = cx.dim(1);
            x = ops::concatenate_owned_axis(&[cx.clone(), x], 1);
            t_pad = (t_pad - cx_len).max(0);
        }
        if t_pad > 0 || self.pad_h > 0 || self.pad_w > 0 {
            x = x.pad(
                &[
                    0, 0, t_pad, 0, self.pad_h, self.pad_h, self.pad_w, self.pad_w, 0, 0,
                ],
                PadMode::Constant,
                0.0,
            );
        }
        let mut y = x.conv3d(&self.weight, self.stride, [0, 0, 0], [1, 1, 1], 1);
        if let Some(ref b) = self.bias {
            y = y.add(b);
        }
        y
    }

    fn forward_cached(&self, x: &Array, cache: &mut [CausalCacheSlot], idx: &mut usize) -> Array {
        let slot = *idx;
        *idx += 1;
        let t_len = x.dim(1);
        let tail_start = (t_len - CACHE_T).max(0);
        let mut cache_x = slice_axis(x, 1, tail_start, t_len);
        let cached_prev = match &cache[slot] {
            CausalCacheSlot::Frames(prev) => Some(prev.clone()),
            _ => None,
        };
        if cache_x.dim(1) < CACHE_T
            && let Some(ref prev) = cached_prev
        {
            let pt = prev.dim(1);
            let last_frame = slice_axis(prev, 1, pt - 1, pt);
            cache_x = ops::concatenate_owned_axis(&[last_frame, cache_x], 1);
        }
        let out = self.forward_raw(x, cached_prev.as_ref());
        cache_x.eval();
        cache[slot] = CausalCacheSlot::Frames(cache_x);
        out
    }
}

/// 2D spatial convolution in `NHWC` `[B, H, W, C]`.
struct WanConv2d {
    weight: Array,
    bias: Option<Array>,
    stride: i32,
    pad: i32,
}

impl WanConv2d {
    #[allow(clippy::too_many_arguments)]
    fn load(
        tensors: &mut HashMap<String, Array>,
        prefix: &str,
        out_c: usize,
        in_c: usize,
        k: usize,
        stride: i32,
        pad: i32,
        dtype: Dtype,
    ) -> Result<Self> {
        let w_key = format!("{prefix}.weight");
        let raw_w = take_tensor(tensors, &w_key)?;
        expect_shape(
            &raw_w,
            &[out_c as i32, in_c as i32, k as i32, k as i32],
            &w_key,
        )?;
        let weight = cast_if_needed(raw_w.transpose_axes(&[0, 2, 3, 1]), dtype);
        weight.eval();
        let bias = if let Some(b) = take_opt_tensor(tensors, &format!("{prefix}.bias")) {
            expect_shape(&b, &[out_c as i32], &format!("{prefix}.bias"))?;
            let b = cast_if_needed(b.reshape(&[1, 1, 1, out_c as i32]), dtype);
            b.eval();
            Some(b)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            stride,
            pad,
        })
    }

    fn forward_nhwc(&self, x: &Array) -> Array {
        let mut y = x.conv2d(
            &self.weight,
            self.stride,
            self.stride,
            self.pad,
            self.pad,
            1,
            1,
            1,
        );
        if let Some(ref b) = self.bias {
            y = y.add(b);
        }
        y
    }
}

fn nearest_upsample_2x_nhwc(x: &Array) -> Array {
    let s = x.shape();
    let (b, h, w, c) = (s[0], s[1], s[2], s[3]);
    let exp = x
        .reshape(&[b, h, 1, w, 1, c])
        .broadcast_to(&[b, h, 2, w, 2, c]);
    exp.reshape(&[b, h * 2, w * 2, c])
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ResampleMode {
    Upsample2d,
    Upsample3d,
    Downsample2d,
    Downsample3d,
}

struct WanResample {
    mode: ResampleMode,
    conv2d: WanConv2d,
    time_conv: Option<WanCausalConv3d>,
}

impl WanResample {
    fn load(
        tensors: &mut HashMap<String, Array>,
        prefix: &str,
        in_c: usize,
        out_c: usize,
        mode: ResampleMode,
        dtype: Dtype,
    ) -> Result<Self> {
        let (stride, pad) = match mode {
            ResampleMode::Upsample2d | ResampleMode::Upsample3d => (1, 1),
            ResampleMode::Downsample2d | ResampleMode::Downsample3d => (2, 0),
        };
        let conv2d = WanConv2d::load(
            tensors,
            &format!("{prefix}.resample.1"),
            out_c,
            in_c,
            3,
            stride,
            pad,
            dtype,
        )?;
        let time_conv = match mode {
            ResampleMode::Upsample3d => Some(WanCausalConv3d::load(
                tensors,
                &format!("{prefix}.time_conv"),
                in_c * 2,
                in_c,
                [3, 1, 1],
                [1, 1, 1],
                [1, 0, 0],
                dtype,
            )?),
            ResampleMode::Downsample3d => Some(WanCausalConv3d::load(
                tensors,
                &format!("{prefix}.time_conv"),
                in_c,
                in_c,
                [3, 1, 1],
                [2, 1, 1],
                [0, 0, 0],
                dtype,
            )?),
            _ => None,
        };
        Ok(Self {
            mode,
            conv2d,
            time_conv,
        })
    }

    fn count_causal_convs(&self) -> usize {
        usize::from(self.time_conv.is_some())
    }

    fn forward(&self, x: &Array, cache: &mut [CausalCacheSlot], idx: &mut usize) -> Array {
        let mut x = x.clone();
        let (b, t, h, w, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3), x.dim(4));

        if self.mode == ResampleMode::Upsample3d
            && let Some(ref tc) = self.time_conv
        {
            let slot = *idx;
            *idx += 1;
            match cache[slot].clone() {
                CausalCacheSlot::Empty => {
                    // First latent frame: skip temporal 2x upsample so T=1 -> 1 decoded frame.
                    cache[slot] = CausalCacheSlot::SkipFirstRep;
                }
                CausalCacheSlot::SkipFirstRep => {
                    let tail_start = (t - CACHE_T).max(0);
                    let tail = slice_axis(&x, 1, tail_start, t);
                    let cache_x = if tail.dim(1) < CACHE_T {
                        let zeros = Array::zeros(tail.shape(), tail.dtype().as_i32());
                        ops::concatenate_owned_axis(&[zeros, tail], 1)
                    } else {
                        tail
                    };
                    cache_x.eval();
                    x = tc.forward_raw(&x, None);
                    cache[slot] = CausalCacheSlot::Frames(cache_x);
                    x = x
                        .reshape(&[b, t, h, w, 2, c])
                        .transpose_axes(&[0, 1, 4, 2, 3, 5])
                        .reshape(&[b, t * 2, h, w, c]);
                }
                CausalCacheSlot::Frames(prev) => {
                    let tail_start = (t - CACHE_T).max(0);
                    let tail = slice_axis(&x, 1, tail_start, t);
                    let cache_x = if tail.dim(1) < CACHE_T {
                        let pt = prev.dim(1);
                        let last = slice_axis(&prev, 1, pt - 1, pt);
                        ops::concatenate_owned_axis(&[last, tail], 1)
                    } else {
                        tail
                    };
                    cache_x.eval();
                    x = tc.forward_raw(&x, Some(&prev));
                    cache[slot] = CausalCacheSlot::Frames(cache_x);
                    x = x
                        .reshape(&[b, t, h, w, 2, c])
                        .transpose_axes(&[0, 1, 4, 2, 3, 5])
                        .reshape(&[b, t * 2, h, w, c]);
                }
            }
        }

        let t_now = x.dim(1);
        let x2d = x.reshape(&[b * t_now, h, w, c]);
        let y2d = match self.mode {
            ResampleMode::Upsample2d | ResampleMode::Upsample3d => {
                self.conv2d.forward_nhwc(&nearest_upsample_2x_nhwc(&x2d))
            }
            ResampleMode::Downsample2d | ResampleMode::Downsample3d => {
                let padded = x2d.pad(&[0, 0, 0, 1, 0, 1, 0, 0], PadMode::Constant, 0.0);
                self.conv2d.forward_nhwc(&padded)
            }
        };
        let (_, h2, w2, c2) = (y2d.dim(0), y2d.dim(1), y2d.dim(2), y2d.dim(3));
        let mut out = y2d.reshape(&[b, t_now, h2, w2, c2]);

        if self.mode == ResampleMode::Downsample3d
            && let Some(ref tc) = self.time_conv
        {
            let slot = *idx;
            *idx += 1;
            match cache[slot].clone() {
                CausalCacheSlot::Empty => {
                    let c_save = out.clone();
                    c_save.eval();
                    cache[slot] = CausalCacheSlot::Frames(c_save);
                }
                CausalCacheSlot::SkipFirstRep => {
                    unreachable!("downsample3d never sets SkipFirstRep")
                }
                CausalCacheSlot::Frames(prev) => {
                    let pt = prev.dim(1);
                    let last = slice_axis(&prev, 1, pt - 1, pt);
                    let cur_t = out.dim(1);
                    let next_cache = slice_axis(&out, 1, cur_t - 1, cur_t);
                    next_cache.eval();
                    let cat = ops::concatenate_owned_axis(&[last, out], 1);
                    out = tc.forward_raw(&cat, None);
                    cache[slot] = CausalCacheSlot::Frames(next_cache);
                }
            }
        }

        out
    }
}

struct WanResidualBlock {
    norm1: WanRmsNorm,
    conv1: WanCausalConv3d,
    norm2: WanRmsNorm,
    conv2: WanCausalConv3d,
    conv_shortcut: Option<WanCausalConv3d>,
}

impl WanResidualBlock {
    fn load(
        tensors: &mut HashMap<String, Array>,
        prefix: &str,
        in_c: usize,
        out_c: usize,
        dtype: Dtype,
    ) -> Result<Self> {
        let norm1 = WanRmsNorm::load(tensors, &format!("{prefix}.norm1"), in_c, dtype)?;
        let conv1 = WanCausalConv3d::load(
            tensors,
            &format!("{prefix}.conv1"),
            out_c,
            in_c,
            [3, 3, 3],
            [1, 1, 1],
            [1, 1, 1],
            dtype,
        )?;
        let norm2 = WanRmsNorm::load(tensors, &format!("{prefix}.norm2"), out_c, dtype)?;
        let conv2 = WanCausalConv3d::load(
            tensors,
            &format!("{prefix}.conv2"),
            out_c,
            out_c,
            [3, 3, 3],
            [1, 1, 1],
            [1, 1, 1],
            dtype,
        )?;
        let conv_shortcut = if in_c != out_c {
            Some(WanCausalConv3d::load(
                tensors,
                &format!("{prefix}.conv_shortcut"),
                out_c,
                in_c,
                [1, 1, 1],
                [1, 1, 1],
                [0, 0, 0],
                dtype,
            )?)
        } else {
            None
        };
        Ok(Self {
            norm1,
            conv1,
            norm2,
            conv2,
            conv_shortcut,
        })
    }

    fn forward(&self, x: &Array, cache: &mut [CausalCacheSlot], idx: &mut usize) -> Array {
        let skip = match &self.conv_shortcut {
            Some(cs) => cs.forward_raw(x, None),
            None => x.clone(),
        };
        let h = cast_if_needed(
            pmetal_runtime::compat::nn::silu(&self.norm1.forward(x)),
            x.dtype(),
        );
        let h = self.conv1.forward_cached(&h, cache, idx);
        let h = cast_if_needed(
            pmetal_runtime::compat::nn::silu(&self.norm2.forward(&h)),
            h.dtype(),
        );
        let h = self.conv2.forward_cached(&h, cache, idx);
        h.add(&skip)
    }
}

struct WanAttentionBlock {
    norm: WanRmsNorm,
    to_qkv: WanConv2d,
    proj: WanConv2d,
}

impl WanAttentionBlock {
    fn load(
        tensors: &mut HashMap<String, Array>,
        prefix: &str,
        dim: usize,
        dtype: Dtype,
    ) -> Result<Self> {
        let norm = WanRmsNorm::load(tensors, &format!("{prefix}.norm"), dim, dtype)?;
        let to_qkv = WanConv2d::load(
            tensors,
            &format!("{prefix}.to_qkv"),
            dim * 3,
            dim,
            1,
            1,
            0,
            dtype,
        )?;
        let proj = WanConv2d::load(tensors, &format!("{prefix}.proj"), dim, dim, 1, 1, 0, dtype)?;
        Ok(Self { norm, to_qkv, proj })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let (b, t, h, w, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3), x.dim(4));
        let bt = b * t;
        let x2d = self.norm.forward(&x.reshape(&[bt, h, w, c]));
        let qkv = self
            .to_qkv
            .forward_nhwc(&x2d)
            .reshape(&[bt, 1, h * w, 3 * c]);
        let parts = ops::split(&qkv, 3, -1);
        let (q, k, v) = (&parts[0], &parts[1], &parts[2]);
        let scale = 1.0 / (c as f32).sqrt();
        let attn = q.sdpa(k, v, scale, "").reshape(&[bt, h, w, c]);
        let proj = self.proj.forward_nhwc(&attn).reshape(&[b, t, h, w, c]);
        Ok(x.add(&proj))
    }
}

struct WanMidBlock {
    resnets: Vec<WanResidualBlock>,
    attentions: Vec<WanAttentionBlock>,
}

impl WanMidBlock {
    fn load(
        tensors: &mut HashMap<String, Array>,
        prefix: &str,
        dim: usize,
        dtype: Dtype,
    ) -> Result<Self> {
        let r0 = WanResidualBlock::load(tensors, &format!("{prefix}.resnets.0"), dim, dim, dtype)?;
        let a0 = WanAttentionBlock::load(tensors, &format!("{prefix}.attentions.0"), dim, dtype)?;
        let r1 = WanResidualBlock::load(tensors, &format!("{prefix}.resnets.1"), dim, dim, dtype)?;
        Ok(Self {
            resnets: vec![r0, r1],
            attentions: vec![a0],
        })
    }

    fn count_causal_convs(&self) -> usize {
        self.resnets.len() * 2
    }

    fn forward(&self, x: &Array, cache: &mut [CausalCacheSlot], idx: &mut usize) -> Result<Array> {
        let mut h = self.resnets[0].forward(x, cache, idx);
        for (attn, res) in self.attentions.iter().zip(&self.resnets[1..]) {
            h = attn.forward(&h)?;
            h = res.forward(&h, cache, idx);
        }
        Ok(h)
    }
}

struct AvgDown3D {
    out_channels: usize,
    factor_t: i32,
    factor_s: i32,
    group_size: usize,
}

impl AvgDown3D {
    fn new(in_c: usize, out_c: usize, factor_t: usize, factor_s: usize) -> Result<Self> {
        let factor = factor_t * factor_s * factor_s;
        if !(in_c * factor).is_multiple_of(out_c) {
            return Err(VideoError::InvalidConfig(format!(
                "AvgDown3D: {in_c} * {factor} not divisible by {out_c}"
            )));
        }
        Ok(Self {
            out_channels: out_c,
            factor_t: factor_t as i32,
            factor_s: factor_s as i32,
            group_size: (in_c * factor) / out_c,
        })
    }

    fn forward(&self, x: &Array) -> Array {
        let (b, mut t, h, w, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3), x.dim(4));
        let pad_t = (self.factor_t - (t % self.factor_t)) % self.factor_t;
        let x = if pad_t > 0 {
            t += pad_t;
            x.pad(&[0, 0, pad_t, 0, 0, 0, 0, 0, 0, 0], PadMode::Constant, 0.0)
        } else {
            x.clone()
        };
        let (tp, hp, wp) = (t / self.factor_t, h / self.factor_s, w / self.factor_s);
        // NDHWC [B, T', ft, H', fs, W', fs, C] -> [B, T', H', W', C, ft, fs, fs] -> mean over group_size
        x.reshape(&[
            b,
            tp,
            self.factor_t,
            hp,
            self.factor_s,
            wp,
            self.factor_s,
            c,
        ])
        .transpose_axes(&[0, 1, 3, 5, 7, 2, 4, 6])
        .reshape(&[
            b,
            tp,
            hp,
            wp,
            self.out_channels as i32,
            self.group_size as i32,
        ])
        .mean_axis(-1, false)
    }
}

struct DupUp3D {
    out_channels: usize,
    factor_t: i32,
    factor_s: i32,
    repeats: usize,
}

impl DupUp3D {
    fn new(in_c: usize, out_c: usize, factor_t: usize, factor_s: usize) -> Result<Self> {
        let factor = factor_t * factor_s * factor_s;
        if !(out_c * factor).is_multiple_of(in_c) {
            return Err(VideoError::InvalidConfig(format!(
                "DupUp3D: {out_c} * {factor} not divisible by {in_c}"
            )));
        }
        Ok(Self {
            out_channels: out_c,
            factor_t: factor_t as i32,
            factor_s: factor_s as i32,
            repeats: (out_c * factor) / in_c,
        })
    }

    fn forward(&self, x: &Array, first_chunk: bool) -> Array {
        let (b, t, h, w, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3), x.dim(4));
        let rep = self.repeats as i32;
        let out_c = self.out_channels as i32;
        let out = x
            .reshape(&[b, t, h, w, c, 1])
            .broadcast_to(&[b, t, h, w, c, rep])
            .reshape(&[
                b,
                t,
                h,
                w,
                out_c,
                self.factor_t,
                self.factor_s,
                self.factor_s,
            ])
            .transpose_axes(&[0, 1, 5, 2, 6, 3, 7, 4])
            .reshape(&[
                b,
                t * self.factor_t,
                h * self.factor_s,
                w * self.factor_s,
                out_c,
            ]);
        if first_chunk && self.factor_t > 1 {
            slice_axis(&out, 1, self.factor_t - 1, out.dim(1))
        } else {
            out
        }
    }
}

enum EncoderLayer {
    Resnet(Box<WanResidualBlock>),
    Resample(WanResample),
    ResidualDown {
        avg_shortcut: AvgDown3D,
        resnets: Vec<WanResidualBlock>,
        downsampler: Option<WanResample>,
    },
}

impl EncoderLayer {
    fn count_causal_convs(&self) -> usize {
        match self {
            Self::Resnet(_) => 2,
            Self::Resample(r) => r.count_causal_convs(),
            Self::ResidualDown {
                resnets,
                downsampler,
                ..
            } => resnets.len() * 2 + downsampler.as_ref().map_or(0, |d| d.count_causal_convs()),
        }
    }

    fn forward(&self, x: &Array, cache: &mut [CausalCacheSlot], idx: &mut usize) -> Array {
        match self {
            Self::Resnet(r) => r.forward(x, cache, idx),
            Self::Resample(r) => r.forward(x, cache, idx),
            Self::ResidualDown {
                avg_shortcut,
                resnets,
                downsampler,
            } => {
                let skip = avg_shortcut.forward(x);
                let mut h = x.clone();
                for r in resnets {
                    h = r.forward(&h, cache, idx);
                }
                if let Some(ds) = downsampler {
                    h = ds.forward(&h, cache, idx);
                }
                h.add(&skip)
            }
        }
    }
}

struct UpStage {
    avg_shortcut: Option<DupUp3D>,
    resnets: Vec<WanResidualBlock>,
    upsampler: Option<WanResample>,
}

impl UpStage {
    fn count_causal_convs(&self) -> usize {
        self.resnets.len() * 2
            + self
                .upsampler
                .as_ref()
                .map_or(0, |u| u.count_causal_convs())
    }

    fn forward(
        &self,
        x: &Array,
        cache: &mut [CausalCacheSlot],
        idx: &mut usize,
        first_chunk: bool,
    ) -> Array {
        let mut h = x.clone();
        for r in &self.resnets {
            h = r.forward(&h, cache, idx);
        }
        if let Some(ref u) = self.upsampler {
            h = u.forward(&h, cache, idx);
        }
        if let Some(ref sc) = self.avg_shortcut {
            h = h.add(&sc.forward(x, first_chunk));
        }
        h
    }
}

struct WanEncoder3d {
    conv_in: WanCausalConv3d,
    down_blocks: Vec<EncoderLayer>,
    mid_block: WanMidBlock,
    norm_out: WanRmsNorm,
    conv_out: WanCausalConv3d,
    conv_count: usize,
}

impl WanEncoder3d {
    fn load(
        tensors: &mut HashMap<String, Array>,
        cfg: &WanVaeConfig,
        dtype: Dtype,
    ) -> Result<Self> {
        let mut dims = vec![cfg.base_dim];
        dims.extend(cfg.dim_mult.iter().map(|&m| cfg.base_dim * m));
        let conv_in = WanCausalConv3d::load(
            tensors,
            "encoder.conv_in",
            dims[0],
            cfg.in_channels,
            [3, 3, 3],
            [1, 1, 1],
            [1, 1, 1],
            dtype,
        )?;

        let mut down_blocks = Vec::new();
        if cfg.is_residual {
            for i in 0..cfg.dim_mult.len() {
                let mut in_dim = dims[i];
                let out_dim = dims[i + 1];
                let down_flag = i + 1 != cfg.dim_mult.len();
                let t_down = down_flag && cfg.temperal_downsample.get(i).copied().unwrap_or(false);
                let p = format!("encoder.down_blocks.{i}");
                let avg_shortcut = AvgDown3D::new(
                    in_dim,
                    out_dim,
                    if t_down { 2 } else { 1 },
                    if down_flag { 2 } else { 1 },
                )?;
                let mut resnets = Vec::with_capacity(cfg.num_res_blocks);
                for r in 0..cfg.num_res_blocks {
                    resnets.push(WanResidualBlock::load(
                        tensors,
                        &format!("{p}.resnets.{r}"),
                        in_dim,
                        out_dim,
                        dtype,
                    )?);
                    in_dim = out_dim;
                }
                let downsampler = if down_flag {
                    let mode = if t_down {
                        ResampleMode::Downsample3d
                    } else {
                        ResampleMode::Downsample2d
                    };
                    Some(WanResample::load(
                        tensors,
                        &format!("{p}.downsampler"),
                        out_dim,
                        out_dim,
                        mode,
                        dtype,
                    )?)
                } else {
                    None
                };
                down_blocks.push(EncoderLayer::ResidualDown {
                    avg_shortcut,
                    resnets,
                    downsampler,
                });
            }
        } else {
            let mut layer_idx = 0usize;
            for i in 0..cfg.dim_mult.len() {
                let mut in_dim = dims[i];
                let out_dim = dims[i + 1];
                for _ in 0..cfg.num_res_blocks {
                    down_blocks.push(EncoderLayer::Resnet(Box::new(WanResidualBlock::load(
                        tensors,
                        &format!("encoder.down_blocks.{layer_idx}"),
                        in_dim,
                        out_dim,
                        dtype,
                    )?)));
                    in_dim = out_dim;
                    layer_idx += 1;
                }
                if i + 1 != cfg.dim_mult.len() {
                    let t_down = cfg.temperal_downsample.get(i).copied().unwrap_or(false);
                    let mode = if t_down {
                        ResampleMode::Downsample3d
                    } else {
                        ResampleMode::Downsample2d
                    };
                    down_blocks.push(EncoderLayer::Resample(WanResample::load(
                        tensors,
                        &format!("encoder.down_blocks.{layer_idx}"),
                        out_dim,
                        out_dim,
                        mode,
                        dtype,
                    )?));
                    layer_idx += 1;
                }
            }
        }

        let last_dim = *dims.last().unwrap_or(&cfg.base_dim);
        let mid_block = WanMidBlock::load(tensors, "encoder.mid_block", last_dim, dtype)?;
        let norm_out = WanRmsNorm::load(tensors, "encoder.norm_out", last_dim, dtype)?;
        let conv_out = WanCausalConv3d::load(
            tensors,
            "encoder.conv_out",
            cfg.z_dim * 2,
            last_dim,
            [3, 3, 3],
            [1, 1, 1],
            [1, 1, 1],
            dtype,
        )?;

        let conv_count = 1
            + down_blocks
                .iter()
                .map(|b| b.count_causal_convs())
                .sum::<usize>()
            + mid_block.count_causal_convs()
            + 1;

        Ok(Self {
            conv_in,
            down_blocks,
            mid_block,
            norm_out,
            conv_out,
            conv_count,
        })
    }

    fn forward(&self, x: &Array, cache: &mut [CausalCacheSlot], idx: &mut usize) -> Result<Array> {
        let mut h = self.conv_in.forward_cached(x, cache, idx);
        for layer in &self.down_blocks {
            h = layer.forward(&h, cache, idx);
        }
        h = self.mid_block.forward(&h, cache, idx)?;
        h = cast_if_needed(
            pmetal_runtime::compat::nn::silu(&self.norm_out.forward(&h)),
            h.dtype(),
        );
        Ok(self.conv_out.forward_cached(&h, cache, idx))
    }
}

struct WanDecoder3d {
    conv_in: WanCausalConv3d,
    mid_block: WanMidBlock,
    up_blocks: Vec<UpStage>,
    norm_out: WanRmsNorm,
    conv_out: WanCausalConv3d,
    conv_count: usize,
}

impl WanDecoder3d {
    fn load(
        tensors: &mut HashMap<String, Array>,
        cfg: &WanVaeConfig,
        dtype: Dtype,
    ) -> Result<Self> {
        let dec_dim = cfg.effective_decoder_base_dim();
        let last_mult = *cfg.dim_mult.last().unwrap_or(&4);
        let mut dims = vec![dec_dim * last_mult];
        dims.extend(cfg.dim_mult.iter().rev().map(|&m| dec_dim * m));
        let t_up: Vec<bool> = cfg.temperal_downsample.iter().copied().rev().collect();

        let conv_in = WanCausalConv3d::load(
            tensors,
            "decoder.conv_in",
            dims[0],
            cfg.z_dim,
            [3, 3, 3],
            [1, 1, 1],
            [1, 1, 1],
            dtype,
        )?;
        let mid_block = WanMidBlock::load(tensors, "decoder.mid_block", dims[0], dtype)?;

        let mut up_blocks = Vec::with_capacity(cfg.dim_mult.len());
        for i in 0..cfg.dim_mult.len() {
            let mut in_dim = dims[i];
            let out_dim = dims[i + 1];
            if i > 0 && !cfg.is_residual {
                in_dim /= 2;
            }
            let up_flag = i + 1 != cfg.dim_mult.len();
            let t_flag = up_flag && t_up.get(i).copied().unwrap_or(false);
            let p = format!("decoder.up_blocks.{i}");

            let avg_shortcut = if cfg.is_residual && up_flag {
                Some(DupUp3D::new(
                    in_dim,
                    out_dim,
                    if t_flag { 2 } else { 1 },
                    2,
                )?)
            } else {
                None
            };

            let mut resnets = Vec::with_capacity(cfg.num_res_blocks + 1);
            let mut cur_in = in_dim;
            for r in 0..=cfg.num_res_blocks {
                resnets.push(WanResidualBlock::load(
                    tensors,
                    &format!("{p}.resnets.{r}"),
                    cur_in,
                    out_dim,
                    dtype,
                )?);
                cur_in = out_dim;
            }

            let upsampler = if up_flag {
                let mode = if t_flag {
                    ResampleMode::Upsample3d
                } else {
                    ResampleMode::Upsample2d
                };
                if cfg.is_residual {
                    Some(WanResample::load(
                        tensors,
                        &format!("{p}.upsampler"),
                        out_dim,
                        out_dim,
                        mode,
                        dtype,
                    )?)
                } else {
                    Some(WanResample::load(
                        tensors,
                        &format!("{p}.upsamplers.0"),
                        out_dim,
                        out_dim / 2,
                        mode,
                        dtype,
                    )?)
                }
            } else {
                None
            };

            up_blocks.push(UpStage {
                avg_shortcut,
                resnets,
                upsampler,
            });
        }

        let final_dim = *dims.last().unwrap_or(&dec_dim);
        let norm_out = WanRmsNorm::load(tensors, "decoder.norm_out", final_dim, dtype)?;
        let conv_out = WanCausalConv3d::load(
            tensors,
            "decoder.conv_out",
            cfg.out_channels,
            final_dim,
            [3, 3, 3],
            [1, 1, 1],
            [1, 1, 1],
            dtype,
        )?;

        let conv_count = 1
            + mid_block.count_causal_convs()
            + up_blocks
                .iter()
                .map(|b| b.count_causal_convs())
                .sum::<usize>()
            + 1;

        Ok(Self {
            conv_in,
            mid_block,
            up_blocks,
            norm_out,
            conv_out,
            conv_count,
        })
    }

    fn forward(
        &self,
        x: &Array,
        cache: &mut [CausalCacheSlot],
        idx: &mut usize,
        first_chunk: bool,
    ) -> Result<Array> {
        let mut h = self.conv_in.forward_cached(x, cache, idx);
        h = self.mid_block.forward(&h, cache, idx)?;
        for up in &self.up_blocks {
            h = up.forward(&h, cache, idx, first_chunk);
        }
        h = cast_if_needed(
            pmetal_runtime::compat::nn::silu(&self.norm_out.forward(&h)),
            h.dtype(),
        );
        Ok(self.conv_out.forward_cached(&h, cache, idx))
    }
}

/// NDHWC patchify (`[B, T, H, W, C]` -> `[B, T, H/p, W/p, C * p * p]`) matching Diffusers.
pub(crate) fn patchify_ndhwc(x: &Array, patch_size: usize) -> Array {
    if patch_size <= 1 {
        return x.clone();
    }
    let s = x.shape();
    let (b, t, h, w, c) = (s[0], s[1], s[2], s[3], s[4]);
    let p = patch_size as i32;
    x.reshape(&[b, t, h / p, p, w / p, p, c])
        .transpose_axes(&[0, 1, 2, 4, 6, 5, 3])
        .reshape(&[b, t, h / p, w / p, c * p * p])
}

/// NDHWC unpatchify (`[B, T, H, W, C * p * p]` -> `[B, T, H*p, W*p, C]`) matching Diffusers.
pub(crate) fn unpatchify_ndhwc(x: &Array, patch_size: usize) -> Array {
    if patch_size <= 1 {
        return x.clone();
    }
    let s = x.shape();
    let (b, t, h, w, cp) = (s[0], s[1], s[2], s[3], s[4]);
    let p = patch_size as i32;
    let c = cp / (p * p);
    x.reshape(&[b, t, h, w, c, p, p])
        .transpose_axes(&[0, 1, 2, 6, 3, 5, 4])
        .reshape(&[b, t, h * p, w * p, c])
}

/// Causal 3D video VAE supporting both Wan2.1 (`z_dim = 16`) and Wan2.2 (`z_dim = 48`).
pub struct AutoencoderKLWan {
    /// Loaded `vae/config.json`.
    pub config: WanVaeConfig,
    quant_conv: WanCausalConv3d,
    post_quant_conv: WanCausalConv3d,
    encoder: WanEncoder3d,
    decoder: WanDecoder3d,
    dtype: Dtype,
}

impl AutoencoderKLWan {
    /// Load from a Diffusers `vae/` component directory in `Float32`.
    pub fn from_dir(vae_dir: &Path) -> Result<Self> {
        Self::from_dir_with_dtype(vae_dir, Dtype::Float32)
    }

    /// Load from a Diffusers `vae/` component directory with configurable compute dtype
    /// (`Dtype::Float32` or `Dtype::Bfloat16`).
    pub fn from_dir_with_dtype(vae_dir: &Path, dtype: Dtype) -> Result<Self> {
        if !matches!(dtype, Dtype::Float32 | Dtype::Bfloat16) {
            return Err(VideoError::InvalidConfig(format!(
                "AutoencoderKLWan only supports Float32 or Bfloat16, got {dtype:?}"
            )));
        }
        let cfg: WanVaeConfig = crate::config::read_json(&vae_dir.join("config.json"))?;
        cfg.validate()?;
        let mut tensors = load_component_tensors(vae_dir, dtype)?;
        Self::from_tensors(cfg, &mut tensors, dtype)
    }

    /// Return the configured compute dtype (`Float32` or `Bfloat16`).
    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    pub(crate) fn from_tensors(
        cfg: WanVaeConfig,
        tensors: &mut HashMap<String, Array>,
        dtype: Dtype,
    ) -> Result<Self> {
        let quant_conv = WanCausalConv3d::load(
            tensors,
            "quant_conv",
            cfg.z_dim * 2,
            cfg.z_dim * 2,
            [1, 1, 1],
            [1, 1, 1],
            [0, 0, 0],
            dtype,
        )?;
        let post_quant_conv = WanCausalConv3d::load(
            tensors,
            "post_quant_conv",
            cfg.z_dim,
            cfg.z_dim,
            [1, 1, 1],
            [1, 1, 1],
            [0, 0, 0],
            dtype,
        )?;
        let encoder = WanEncoder3d::load(tensors, &cfg, dtype)?;
        let decoder = WanDecoder3d::load(tensors, &cfg, dtype)?;
        ensure_all_consumed(tensors, "AutoencoderKLWan")?;
        Ok(Self {
            config: cfg,
            quant_conv,
            post_quant_conv,
            encoder,
            decoder,
            dtype,
        })
    }

    /// Normalize raw VAE posterior latents `[B, T, H, W, Z]` using `latents_mean` / `latents_std`.
    pub fn normalize_latents(&self, z: &Array) -> Array {
        if self.config.latents_mean.is_empty() || self.config.latents_std.is_empty() {
            return z.clone();
        }
        let c = self.config.z_dim as i32;
        let mean = Array::from_slice(&self.config.latents_mean, &[1, 1, 1, 1, c]);
        let inv_std: Vec<f32> = self.config.latents_std.iter().map(|s| 1.0 / s).collect();
        let inv_std_arr = Array::from_slice(&inv_std, &[1, 1, 1, 1, c]);
        cast_if_needed(z.clone(), Dtype::Float32)
            .subtract(&mean)
            .multiply(&inv_std_arr)
    }

    /// Denormalize diffusion latents `[B, T, H, W, Z]` back into VAE posterior space before decode.
    pub fn denormalize_latents(&self, z: &Array) -> Array {
        if self.config.latents_mean.is_empty() || self.config.latents_std.is_empty() {
            return z.clone();
        }
        let c = self.config.z_dim as i32;
        let mean = Array::from_slice(&self.config.latents_mean, &[1, 1, 1, 1, c]);
        let std_arr = Array::from_slice(&self.config.latents_std, &[1, 1, 1, 1, c]);
        cast_if_needed(z.clone(), Dtype::Float32)
            .multiply(&std_arr)
            .add(&mean)
    }

    /// Deterministically encode `NDHWC` video `[B, T, H, W, 3]` into posterior mean latents
    /// `[B, 1 + (T - 1) / 4, H / s, W / s, Z]` (unnormalized).
    pub fn encode_mode(&self, video_ndhwc: &Array) -> Result<Array> {
        let mut x = cast_if_needed(video_ndhwc.clone(), self.dtype);
        if let Some(p) = self.config.patch_size {
            x = patchify_ndhwc(&x, p);
        }
        let num_frames = x.dim(1);
        let chunks = 1 + (num_frames - 1) / 4;
        let mut cache = vec![CausalCacheSlot::Empty; self.encoder.conv_count];
        let mut outs = Vec::with_capacity(chunks as usize);
        for i in 0..chunks {
            let chunk = if i == 0 {
                slice_axis(&x, 1, 0, 1)
            } else {
                let start = 1 + 4 * (i - 1);
                let end = (1 + 4 * i).min(num_frames);
                slice_axis(&x, 1, start, end)
            };
            let mut idx = 0usize;
            let enc = self.encoder.forward(&chunk, &mut cache, &mut idx)?;
            enc.eval();
            outs.push(enc);
        }
        let full = ops::concatenate_owned_axis(&outs, 1);
        let q = self.quant_conv.forward_raw(&full, None);
        let z_dim = self.config.z_dim as i32;
        let mean = slice_axis(&q, 4, 0, z_dim);
        mean.eval();
        Ok(mean)
    }

    /// Decode `NDHWC` latents `[B, T_lat, H_lat, W_lat, Z]` (already denormalized!) into
    /// pixel frames `[B, 1 + (T_lat - 1) * 4, H_out, W_out, 3]` clamped to `[-1, 1]`.
    pub fn decode(&self, latents_ndhwc: &Array, tiled: bool) -> Result<Array> {
        if tiled {
            return self.decode_tiled(latents_ndhwc);
        }
        let z = cast_if_needed(latents_ndhwc.clone(), self.dtype);
        let num_frames = z.dim(1);
        let x = self.post_quant_conv.forward_raw(&z, None);
        x.eval();

        let mut cache = vec![CausalCacheSlot::Empty; self.decoder.conv_count];
        let mut decoded_chunks = Vec::with_capacity(num_frames as usize);
        for i in 0..num_frames {
            let chunk = slice_axis(&x, 1, i, i + 1);
            let mut idx = 0usize;
            let dec = self.decoder.forward(&chunk, &mut cache, &mut idx, i == 0)?;
            dec.eval();
            decoded_chunks.push(dec);
        }
        let mut out = ops::concatenate_owned_axis(&decoded_chunks, 1);
        if let Some(p) = self.config.patch_size {
            out = unpatchify_ndhwc(&out, p);
        }
        let clamped = ops::maximum(
            &ops::minimum(&out, &Array::from_f32(1.0)),
            &Array::from_f32(-1.0),
        );
        clamped.eval();
        Ok(clamped)
    }

    fn decode_tiled(&self, latents_ndhwc: &Array) -> Result<Array> {
        let s = latents_ndhwc.shape();
        let (b, num_frames, h_lat, w_lat) = (s[0], s[1], s[2], s[3]);
        let comp_s = self.config.latent_spatial_stride() as i32;
        let patch = self.config.patch_size.unwrap_or(1) as i32;
        let tile_sample_min = 256;
        let tile_sample_stride = 192;
        let tile_lat_min = (tile_sample_min / comp_s).max(1);
        let tile_lat_stride = (tile_sample_stride / comp_s).max(1);

        if w_lat <= tile_lat_min && h_lat <= tile_lat_min {
            return self.decode(latents_ndhwc, false);
        }

        let pre_patch_h = (h_lat * comp_s) / patch;
        let pre_patch_w = (w_lat * comp_s) / patch;
        let step_out = tile_sample_stride / patch;
        let min_out = tile_sample_min / patch;
        let blend_len = min_out - step_out;

        // Stream one row-band at a time in `self.dtype`, keeping only the bottom
        // `blend_len` strip from the previous row and the right `blend_len` strip
        // of the vertically-blended left neighbor (bilinear corner blending).
        let mut prev_row_strips: Vec<Array> = Vec::new();
        let mut result_rows: Vec<Array> = Vec::new();
        let mut y = 0;
        let mut ri = 0usize;
        while y < h_lat {
            let y_end = (y + tile_lat_min).min(h_lat);
            let mut next_row_strips: Vec<Array> = Vec::new();
            let mut prev_col_strip: Option<Array> = None;
            let mut result_cols: Vec<Array> = Vec::new();
            let mut x = 0;
            let mut ci = 0usize;
            while x < w_lat {
                let x_end = (x + tile_lat_min).min(w_lat);
                let mut cache = vec![CausalCacheSlot::Empty; self.decoder.conv_count];
                let mut frames = Vec::with_capacity(num_frames as usize);
                for f in 0..num_frames {
                    let tile =
                        latents_ndhwc.slice(&[0, f, y, x, 0], &[b, f + 1, y_end, x_end, s[4]]);
                    let pq = self
                        .post_quant_conv
                        .forward_raw(&cast_if_needed(tile, self.dtype), None);
                    let mut idx = 0usize;
                    let dec = self.decoder.forward(&pq, &mut cache, &mut idx, f == 0)?;
                    dec.eval();
                    frames.push(dec);
                }
                let raw_tile = cast_if_needed(ops::concatenate_owned_axis(&frames, 1), self.dtype);
                let (blended, next_bottom, next_right) = blend_streamed_tile(
                    (ri > 0).then(|| &prev_row_strips[ci]),
                    prev_col_strip.as_ref(),
                    raw_tile,
                    blend_len,
                    step_out,
                    b,
                );
                blended.eval();
                next_bottom.eval();
                next_right.eval();
                next_row_strips.push(next_bottom);
                prev_col_strip = Some(next_right);
                result_cols.push(blended);
                x += tile_lat_stride;
                ci += 1;
            }
            let row_band = ops::concatenate_owned_axis(&result_cols, 3);
            row_band.eval();
            result_rows.push(row_band);
            prev_row_strips = next_row_strips;
            y += tile_lat_stride;
            ri += 1;
        }

        let mut out = ops::concatenate_owned_axis(&result_rows, 2);
        out = out.slice(
            &[0, 0, 0, 0, 0],
            &[
                b,
                out.dim(1),
                pre_patch_h.min(out.dim(2)),
                pre_patch_w.min(out.dim(3)),
                out.dim(4),
            ],
        );
        if let Some(p) = self.config.patch_size {
            out = unpatchify_ndhwc(&out, p);
        }
        let clamped = ops::maximum(
            &ops::minimum(&out, &Array::from_f32(1.0)),
            &Array::from_f32(-1.0),
        );
        clamped.eval();
        clear_cache();
        Ok(clamped)
    }
}

/// Blend one decoded tile against the previous row's bottom strip and the previous
/// column's *vertically blended* right strip, returning `(cropped_tile, next_bottom_strip, next_right_strip)`.
///
/// Blending horizontally against the vertically-blended left neighbor (instead of the raw tile)
/// yields an exact bilinear blend in 4-tile overlap corners and eliminates corner seams.
pub(crate) fn blend_streamed_tile(
    above_strip: Option<&Array>,
    left_vblended_strip: Option<&Array>,
    raw_tile: Array,
    blend_len: i32,
    step_out: i32,
    batch: i32,
) -> (Array, Array, Array) {
    let keep_h = blend_len.max(0).min(raw_tile.dim(2));
    let next_bottom = slice_axis(&raw_tile, 2, raw_tile.dim(2) - keep_h, raw_tile.dim(2));

    let vblended = if let Some(above) = above_strip {
        blend_vertical(above, &raw_tile, blend_len)
    } else {
        raw_tile
    };
    let hblended = if let Some(left) = left_vblended_strip {
        blend_horizontal(left, &vblended, blend_len)
    } else {
        vblended
    };
    let keep_w = blend_len.max(0).min(hblended.dim(3));
    let next_right = slice_axis(&hblended, 3, hblended.dim(3) - keep_w, hblended.dim(3));

    let h_crop = step_out.min(hblended.dim(2));
    let w_crop = step_out.min(hblended.dim(3));
    let cropped = hblended.slice(
        &[0, 0, 0, 0, 0],
        &[batch, hblended.dim(1), h_crop, w_crop, hblended.dim(4)],
    );
    (cropped, next_bottom, next_right)
}

pub(crate) fn blend_vertical(above: &Array, below: &Array, blend_extent: i32) -> Array {
    let ext = blend_extent.min(above.dim(2)).min(below.dim(2));
    if ext <= 0 {
        return below.clone();
    }
    let out_dtype = below.dtype();
    let a_bot = cast_if_needed(
        slice_axis(above, 2, above.dim(2) - ext, above.dim(2)),
        Dtype::Float32,
    );
    let b_top = cast_if_needed(slice_axis(below, 2, 0, ext), Dtype::Float32);
    let weights: Vec<f32> = (0..ext).map(|y| (y as f32) / (ext as f32)).collect();
    let w_b = Array::from_slice(&weights, &[1, 1, ext, 1, 1]);
    let w_a = Array::from_f32(1.0).subtract(&w_b);
    let blended = cast_if_needed(a_bot.multiply(&w_a).add(&b_top.multiply(&w_b)), out_dtype);
    if ext < below.dim(2) {
        let rest = slice_axis(below, 2, ext, below.dim(2));
        ops::concatenate_owned_axis(&[blended, rest], 2)
    } else {
        blended
    }
}

pub(crate) fn blend_horizontal(left: &Array, right: &Array, blend_extent: i32) -> Array {
    let ext = blend_extent.min(left.dim(3)).min(right.dim(3));
    if ext <= 0 {
        return right.clone();
    }
    let out_dtype = right.dtype();
    let l_right = cast_if_needed(
        slice_axis(left, 3, left.dim(3) - ext, left.dim(3)),
        Dtype::Float32,
    );
    let r_left = cast_if_needed(slice_axis(right, 3, 0, ext), Dtype::Float32);
    let weights: Vec<f32> = (0..ext).map(|x| (x as f32) / (ext as f32)).collect();
    let w_r = Array::from_slice(&weights, &[1, 1, 1, ext, 1]);
    let w_l = Array::from_f32(1.0).subtract(&w_r);
    let blended = cast_if_needed(
        l_right.multiply(&w_l).add(&r_left.multiply(&w_r)),
        out_dtype,
    );
    if ext < right.dim(3) {
        let rest = slice_axis(right, 3, ext, right.dim(3));
        ops::concatenate_owned_axis(&[blended, rest], 3)
    } else {
        blended
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patchify_unpatchify_roundtrip_is_exact() {
        let data: Vec<f32> = (0..(2 * 4 * 4 * 3)).map(|i| i as f32).collect();
        let x = Array::from_slice(&data, &[1, 2, 4, 4, 3]);
        let p = patchify_ndhwc(&x, 2);
        assert_eq!(p.shape(), &[1, 2, 2, 2, 12]);
        let u = unpatchify_ndhwc(&p, 2);
        u.eval();
        assert_eq!(u.shape(), &[1, 2, 4, 4, 3]);
        assert_eq!(u.as_slice::<f32>(), &data[..]);
    }

    #[test]
    fn avg_down_and_dup_up_preserve_constants() {
        let avg = AvgDown3D::new(4, 4, 2, 2).unwrap();
        let x = Array::ones(&[1, 3, 4, 4, 4], Dtype::Float32.as_i32());
        let y = avg.forward(&x);
        y.eval();
        // T=3 pads by 1 -> T=4 -> T'=2, H'=2, W'=2
        assert_eq!(y.shape(), &[1, 2, 2, 2, 4]);
        let dup = DupUp3D::new(4, 4, 2, 2).unwrap();
        let u0 = dup.forward(
            &Array::ones(&[1, 1, 2, 2, 4], Dtype::Float32.as_i32()),
            true,
        );
        u0.eval();
        assert_eq!(u0.shape(), &[1, 1, 4, 4, 4]);
        let u1 = dup.forward(
            &Array::ones(&[1, 1, 2, 2, 4], Dtype::Float32.as_i32()),
            false,
        );
        u1.eval();
        assert_eq!(u1.shape(), &[1, 2, 4, 4, 4]);
    }

    #[test]
    fn streamed_tile_corner_blend_is_bilinear_and_preserves_bf16() {
        for dtype in [Dtype::Float32, Dtype::Bfloat16] {
            let tile_val = |v: f32| {
                cast_if_needed(
                    Array::full(&[1, 1, 8, 8, 1], v, Dtype::Float32.as_i32()),
                    dtype,
                )
            };
            // 2x2 grid of constant tiles: T00=0, T01=1, T10=2, T11=3, blend=4, step=4.
            let t00 = tile_val(0.0);
            let t01 = tile_val(1.0);
            let t10 = tile_val(2.0);
            let t11 = tile_val(3.0);

            let (_c00, b00, r00) = blend_streamed_tile(None, None, t00, 4, 4, 1);
            let (_c01, b01, _r01) = blend_streamed_tile(None, Some(&r00), t01, 4, 4, 1);
            let (_c10, _b10, r10) = blend_streamed_tile(Some(&b00), None, t10, 4, 4, 1);
            let (c11, _b11, _r11) = blend_streamed_tile(Some(&b01), Some(&r10), t11, 4, 4, 1);

            assert_eq!(c11.dtype(), dtype);
            let f = cast_if_needed(c11, Dtype::Float32);
            f.eval();
            let got = f.as_slice::<f32>();
            assert_eq!(got.len(), 16);
            for y in 0..4 {
                let wy = (y as f32) / 4.0;
                for x in 0..4 {
                    let wx = (x as f32) / 4.0;
                    let want = (1.0 - wx) * (1.0 - wy) * 0.0
                        + wx * (1.0 - wy) * 1.0
                        + (1.0 - wx) * wy * 2.0
                        + wx * wy * 3.0;
                    let err = (got[y * 4 + x] - want).abs();
                    assert!(
                        err < 2e-2,
                        "corner seam at ({y},{x}) dtype={dtype:?}: got={} want={want}",
                        got[y * 4 + x]
                    );
                }
            }
        }
    }

    fn insert_conv3d(
        t: &mut HashMap<String, Array>,
        prefix: &str,
        out_c: usize,
        in_c: usize,
        k: [usize; 3],
    ) {
        t.insert(
            format!("{prefix}.weight"),
            Array::zeros(
                &[
                    out_c as i32,
                    in_c as i32,
                    k[0] as i32,
                    k[1] as i32,
                    k[2] as i32,
                ],
                Dtype::Float32.as_i32(),
            ),
        );
        t.insert(
            format!("{prefix}.bias"),
            Array::zeros(&[out_c as i32], Dtype::Float32.as_i32()),
        );
    }

    fn insert_conv2d(
        t: &mut HashMap<String, Array>,
        prefix: &str,
        out_c: usize,
        in_c: usize,
        k: usize,
    ) {
        t.insert(
            format!("{prefix}.weight"),
            Array::zeros(
                &[out_c as i32, in_c as i32, k as i32, k as i32],
                Dtype::Float32.as_i32(),
            ),
        );
        t.insert(
            format!("{prefix}.bias"),
            Array::zeros(&[out_c as i32], Dtype::Float32.as_i32()),
        );
    }

    fn insert_resnet(t: &mut HashMap<String, Array>, prefix: &str, in_c: usize, out_c: usize) {
        t.insert(
            format!("{prefix}.norm1.gamma"),
            Array::ones(&[in_c as i32, 1, 1, 1], Dtype::Float32.as_i32()),
        );
        insert_conv3d(t, &format!("{prefix}.conv1"), out_c, in_c, [3, 3, 3]);
        t.insert(
            format!("{prefix}.norm2.gamma"),
            Array::ones(&[out_c as i32, 1, 1, 1], Dtype::Float32.as_i32()),
        );
        insert_conv3d(t, &format!("{prefix}.conv2"), out_c, out_c, [3, 3, 3]);
        if in_c != out_c {
            insert_conv3d(
                t,
                &format!("{prefix}.conv_shortcut"),
                out_c,
                in_c,
                [1, 1, 1],
            );
        }
    }

    fn insert_mid(t: &mut HashMap<String, Array>, prefix: &str, dim: usize) {
        insert_resnet(t, &format!("{prefix}.resnets.0"), dim, dim);
        t.insert(
            format!("{prefix}.attentions.0.norm.gamma"),
            Array::ones(&[dim as i32, 1, 1], Dtype::Float32.as_i32()),
        );
        insert_conv2d(t, &format!("{prefix}.attentions.0.to_qkv"), dim * 3, dim, 1);
        insert_conv2d(t, &format!("{prefix}.attentions.0.proj"), dim, dim, 1);
        insert_resnet(t, &format!("{prefix}.resnets.1"), dim, dim);
    }

    #[test]
    fn synthetic_wan22_and_wan21_vae_encode_and_decode_match_shapes() {
        // 1. Wan2.2-style residual VAE (patch_size=2, 16x16x4 total compression)
        let cfg22 = WanVaeConfig {
            base_dim: 4,
            decoder_base_dim: Some(4),
            z_dim: 4,
            dim_mult: vec![1, 2, 2, 2],
            num_res_blocks: 1,
            temperal_downsample: vec![false, true, true],
            is_residual: true,
            in_channels: 12,
            out_channels: 12,
            patch_size: Some(2),
            scale_factor_spatial: 16,
            scale_factor_temporal: 4,
            latents_mean: vec![0.0; 4],
            latents_std: vec![1.0; 4],
        };
        let mut t22 = HashMap::new();
        insert_conv3d(&mut t22, "quant_conv", 8, 8, [1, 1, 1]);
        insert_conv3d(&mut t22, "post_quant_conv", 4, 4, [1, 1, 1]);
        insert_conv3d(&mut t22, "encoder.conv_in", 4, 12, [3, 3, 3]);
        for (i, (ic, oc, td, df)) in [
            (4, 4, false, true),
            (4, 8, true, true),
            (8, 8, true, true),
            (8, 8, false, false),
        ]
        .into_iter()
        .enumerate()
        {
            insert_resnet(
                &mut t22,
                &format!("encoder.down_blocks.{i}.resnets.0"),
                ic,
                oc,
            );
            if df {
                insert_conv2d(
                    &mut t22,
                    &format!("encoder.down_blocks.{i}.downsampler.resample.1"),
                    oc,
                    oc,
                    3,
                );
                if td {
                    insert_conv3d(
                        &mut t22,
                        &format!("encoder.down_blocks.{i}.downsampler.time_conv"),
                        oc,
                        oc,
                        [3, 1, 1],
                    );
                }
            }
        }
        insert_mid(&mut t22, "encoder.mid_block", 8);
        t22.insert(
            "encoder.norm_out.gamma".into(),
            Array::ones(&[8, 1, 1, 1], Dtype::Float32.as_i32()),
        );
        insert_conv3d(&mut t22, "encoder.conv_out", 8, 8, [3, 3, 3]);

        insert_conv3d(&mut t22, "decoder.conv_in", 8, 4, [3, 3, 3]);
        insert_mid(&mut t22, "decoder.mid_block", 8);
        for (i, (ic, oc, tu, uf)) in [
            (8, 8, true, true),
            (8, 8, true, true),
            (8, 8, false, true),
            (8, 4, false, false),
        ]
        .into_iter()
        .enumerate()
        {
            insert_resnet(
                &mut t22,
                &format!("decoder.up_blocks.{i}.resnets.0"),
                ic,
                oc,
            );
            insert_resnet(
                &mut t22,
                &format!("decoder.up_blocks.{i}.resnets.1"),
                oc,
                oc,
            );
            if uf {
                insert_conv2d(
                    &mut t22,
                    &format!("decoder.up_blocks.{i}.upsampler.resample.1"),
                    oc,
                    oc,
                    3,
                );
                if tu {
                    insert_conv3d(
                        &mut t22,
                        &format!("decoder.up_blocks.{i}.upsampler.time_conv"),
                        oc * 2,
                        oc,
                        [3, 1, 1],
                    );
                }
            }
        }
        t22.insert(
            "decoder.norm_out.gamma".into(),
            Array::ones(&[4, 1, 1, 1], Dtype::Float32.as_i32()),
        );
        insert_conv3d(&mut t22, "decoder.conv_out", 12, 4, [3, 3, 3]);

        let vae22 = AutoencoderKLWan::from_tensors(cfg22, &mut t22, Dtype::Float32).unwrap();
        let vid = Array::zeros(&[1, 5, 32, 32, 3], Dtype::Float32.as_i32());
        let z22 = vae22.encode_mode(&vid).unwrap();
        assert_eq!(z22.shape(), &[1, 2, 2, 2, 4]);
        let dec22 = vae22.decode(&z22, false).unwrap();
        assert_eq!(dec22.shape(), &[1, 5, 32, 32, 3]);

        // 2. Wan2.1-style non-residual VAE (patch_size=None, 8x8x4 compression)
        let cfg21 = WanVaeConfig {
            base_dim: 4,
            decoder_base_dim: None,
            z_dim: 2,
            dim_mult: vec![1, 2, 2, 2],
            num_res_blocks: 1,
            temperal_downsample: vec![false, true, true],
            is_residual: false,
            in_channels: 3,
            out_channels: 3,
            patch_size: None,
            scale_factor_spatial: 8,
            scale_factor_temporal: 4,
            latents_mean: vec![0.0; 2],
            latents_std: vec![1.0; 2],
        };
        let mut t21 = HashMap::new();
        insert_conv3d(&mut t21, "quant_conv", 4, 4, [1, 1, 1]);
        insert_conv3d(&mut t21, "post_quant_conv", 2, 2, [1, 1, 1]);
        insert_conv3d(&mut t21, "encoder.conv_in", 4, 3, [3, 3, 3]);
        // Stage 0: resnet(4->4), downsample2d(4)
        insert_resnet(&mut t21, "encoder.down_blocks.0", 4, 4);
        insert_conv2d(&mut t21, "encoder.down_blocks.1.resample.1", 4, 4, 3);
        // Stage 1: resnet(4->8), downsample3d(8)
        insert_resnet(&mut t21, "encoder.down_blocks.2", 4, 8);
        insert_conv2d(&mut t21, "encoder.down_blocks.3.resample.1", 8, 8, 3);
        insert_conv3d(&mut t21, "encoder.down_blocks.3.time_conv", 8, 8, [3, 1, 1]);
        // Stage 2: resnet(8->8), downsample3d(8)
        insert_resnet(&mut t21, "encoder.down_blocks.4", 8, 8);
        insert_conv2d(&mut t21, "encoder.down_blocks.5.resample.1", 8, 8, 3);
        insert_conv3d(&mut t21, "encoder.down_blocks.5.time_conv", 8, 8, [3, 1, 1]);
        // Stage 3: resnet(8->8)
        insert_resnet(&mut t21, "encoder.down_blocks.6", 8, 8);
        insert_mid(&mut t21, "encoder.mid_block", 8);
        t21.insert(
            "encoder.norm_out.gamma".into(),
            Array::ones(&[8, 1, 1, 1], Dtype::Float32.as_i32()),
        );
        insert_conv3d(&mut t21, "encoder.conv_out", 4, 8, [3, 3, 3]);

        insert_conv3d(&mut t21, "decoder.conv_in", 8, 2, [3, 3, 3]);
        insert_mid(&mut t21, "decoder.mid_block", 8);
        for (i, (ic, oc, tu, uf)) in [
            (8, 8, true, true),
            (4, 8, true, true),
            (4, 8, false, true),
            (4, 4, false, false),
        ]
        .into_iter()
        .enumerate()
        {
            insert_resnet(
                &mut t21,
                &format!("decoder.up_blocks.{i}.resnets.0"),
                ic,
                oc,
            );
            insert_resnet(
                &mut t21,
                &format!("decoder.up_blocks.{i}.resnets.1"),
                oc,
                oc,
            );
            if uf {
                insert_conv2d(
                    &mut t21,
                    &format!("decoder.up_blocks.{i}.upsamplers.0.resample.1"),
                    oc / 2,
                    oc,
                    3,
                );
                if tu {
                    insert_conv3d(
                        &mut t21,
                        &format!("decoder.up_blocks.{i}.upsamplers.0.time_conv"),
                        oc * 2,
                        oc,
                        [3, 1, 1],
                    );
                }
            }
        }
        t21.insert(
            "decoder.norm_out.gamma".into(),
            Array::ones(&[4, 1, 1, 1], Dtype::Float32.as_i32()),
        );
        insert_conv3d(&mut t21, "decoder.conv_out", 3, 4, [3, 3, 3]);

        let vae21 = AutoencoderKLWan::from_tensors(cfg21, &mut t21, Dtype::Float32).unwrap();
        let vid21 = Array::zeros(&[1, 5, 16, 16, 3], Dtype::Float32.as_i32());
        let z21 = vae21.encode_mode(&vid21).unwrap();
        assert_eq!(z21.shape(), &[1, 2, 2, 2, 2]);
        let dec21 = vae21.decode(&z21, false).unwrap();
        assert_eq!(dec21.shape(), &[1, 5, 16, 16, 3]);
    }
}
