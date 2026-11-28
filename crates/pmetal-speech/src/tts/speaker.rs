//! The speaker encoder of Qwen3-TTS's Base models: a voice, from a few seconds
//! of it, as one vector the talker reads where a CustomVoice model reads a
//! named speaker.
//!
//! It is ECAPA-TDNN (Desplanques et al., 2020): a time-delay layer, three
//! SE-Res2Net blocks of dilated convolutions, their outputs aggregated, then
//! attentive statistics pooling (the mean and spread of every channel over
//! time, weighted by learned attention) projected to the talker's width. It
//! reads BigVGAN's log-mel front end at 24 kHz: 128 Slaney bins, a 1024-point
//! FFT, a hop of 256 and frequencies up to 12 kHz.

use crate::error::{Result, SpeechError};
use pmetal_runtime::compat::{Array, nn, ops};
use pmetal_runtime::impl_module_params;
use pmetal_vocoder::BigVGANConfig;
use pmetal_vocoder::audio::MelFrontEnd;
use serde::Deserialize;
use std::collections::HashMap;

/// The audio rate the encoder reads.
pub const SPEAKER_SAMPLE_RATE: u32 = 24_000;

/// The speaker encoder's shape (`speaker_encoder_config`).
#[derive(Debug, Clone, Deserialize)]
pub struct SpeakerEncoderConfig {
    /// Mel bins of the input.
    #[serde(default = "default_mel_dim")]
    pub mel_dim: i32,
    /// The output width: the talker's.
    pub enc_dim: i32,
    /// Channels of each block; the last is the aggregation's.
    #[serde(default = "default_channels")]
    pub enc_channels: Vec<i32>,
    /// Kernel of each block.
    #[serde(default = "default_kernels")]
    pub enc_kernel_sizes: Vec<i32>,
    /// Dilation of each block.
    #[serde(default = "default_dilations")]
    pub enc_dilations: Vec<i32>,
    /// Width of the pooling's attention.
    #[serde(default = "default_attention")]
    pub enc_attention_channels: i32,
    /// Res2Net splits.
    #[serde(default = "default_scale")]
    pub enc_res2net_scale: i32,
    /// Squeeze-excitation width.
    #[serde(default = "default_attention")]
    pub enc_se_channels: i32,
}

fn default_mel_dim() -> i32 {
    128
}
fn default_channels() -> Vec<i32> {
    vec![512, 512, 512, 512, 1536]
}
fn default_kernels() -> Vec<i32> {
    vec![5, 3, 3, 3, 1]
}
fn default_dilations() -> Vec<i32> {
    vec![1, 2, 3, 4, 1]
}
fn default_attention() -> i32 {
    128
}
fn default_scale() -> i32 {
    8
}

/// A convolution with reflect "same" padding, then ReLU.
#[derive(Debug)]
pub(crate) struct Tdnn {
    pub(crate) conv: nn::Conv1d,
    /// Left and right padding.
    pad: (i32, i32),
}
impl_module_params!(Tdnn; conv);

/// A kernel-1 convolution: "same" needs no padding.
fn pointwise(input: i32, output: i32) -> Result<nn::Conv1d> {
    Ok(nn::Conv1dBuilder::new(input, output, 1).build()?)
}

impl Tdnn {
    fn new(input: i32, output: i32, kernel: i32, dilation: i32) -> Result<Self> {
        let total = dilation * (kernel - 1);
        Ok(Self {
            conv: nn::Conv1dBuilder::new(input, output, kernel)
                .dilation(dilation)
                .build()?,
            pad: (total / 2, total - total / 2),
        })
    }

    /// `[batch, time, channels]`, reflect-padded so the length is kept.
    fn forward(&self, x: &Array) -> Array {
        let x = match self.pad {
            (0, 0) => x.clone(),
            (left, right) => ops::pad(
                x,
                &[(0, 0), (left, right), (0, 0)],
                Some(ops::PadMode::Reflect),
                None,
            ),
        };
        self.conv.forward(&x).relu()
    }
}

/// Res2Net: the channels in `scale` groups, each after the first convolved
/// with the previous group's output added.
#[derive(Debug)]
pub(crate) struct Res2Net {
    pub(crate) blocks: Vec<Tdnn>,
}
impl_module_params!(Res2Net; blocks);

impl Res2Net {
    fn forward(&self, x: &Array) -> Array {
        let scale = self.blocks.len() as i32 + 1;
        let width = x.dim(2) / scale;
        let part = |i: i32| ops::slice_axis(x, 2, i * width, (i + 1) * width);
        let mut outputs = vec![part(0)];
        for (i, block) in self.blocks.iter().enumerate() {
            let input = match i {
                0 => part(1),
                _ => part(i as i32 + 1).add(outputs.last().expect("one output")),
            };
            outputs.push(block.forward(&input));
        }
        ops::concatenate_owned_axis(&outputs, 2)
    }
}

/// Squeeze-excitation: each channel scaled by a gate from the time-average
/// of all of them.
#[derive(Debug)]
pub(crate) struct SqueezeExcitation {
    pub(crate) conv1: nn::Conv1d,
    pub(crate) conv2: nn::Conv1d,
}
impl_module_params!(SqueezeExcitation; conv1, conv2);

impl SqueezeExcitation {
    fn forward(&self, x: &Array) -> Array {
        let gate = x.mean_axes(&[1], true);
        let gate = self
            .conv2
            .forward(&self.conv1.forward(&gate).relu())
            .sigmoid();
        x.multiply(&gate)
    }
}

/// TDNN, Res2Net, TDNN and squeeze-excitation, around a residual.
#[derive(Debug)]
pub(crate) struct SeRes2NetBlock {
    pub(crate) tdnn1: Tdnn,
    pub(crate) res2net_block: Res2Net,
    pub(crate) tdnn2: Tdnn,
    pub(crate) se_block: SqueezeExcitation,
}
impl_module_params!(SeRes2NetBlock; tdnn1, res2net_block, tdnn2, se_block);

impl SeRes2NetBlock {
    fn forward(&self, x: &Array) -> Array {
        let h = self
            .tdnn2
            .forward(&self.res2net_block.forward(&self.tdnn1.forward(x)));
        x.add(&self.se_block.forward(&h))
    }
}

/// Attentive statistics pooling: each channel's mean and standard deviation
/// over time, weighted by attention computed from the frames and the
/// utterance's plain statistics.
#[derive(Debug)]
pub(crate) struct AttentivePooling {
    pub(crate) tdnn: Tdnn,
    pub(crate) conv: nn::Conv1d,
}
impl_module_params!(AttentivePooling; tdnn, conv);

/// The floor under a variance before its square root.
const VARIANCE_FLOOR: f32 = 1e-12;

/// The weighted mean and standard deviation over time of `x`
/// (`[batch, time, channels]`) under `weights` summing to one over time:
/// `[batch, 1, channels]` each.
fn statistics(x: &Array, weights: &Array) -> (Array, Array) {
    let mean = x.multiply(weights).sum_axes(&[1], true);
    let deviation = x.subtract(&mean);
    let variance = weights
        .multiply(&deviation.multiply(&deviation))
        .sum_axes(&[1], true)
        .maximum(&Array::from_f32(VARIANCE_FLOOR));
    (mean, variance.sqrt())
}

impl AttentivePooling {
    /// `[batch, 1, 2 * channels]`.
    fn forward(&self, x: &Array) -> Array {
        let time = x.dim(1);
        let uniform = Array::from_f32(1.0 / time as f32);
        let (mean, std) = statistics(x, &uniform);
        let shape = x.shape().to_vec();
        let context = ops::concatenate_axis(
            &[x, &mean.broadcast_to(&shape), &std.broadcast_to(&shape)],
            2,
        );
        let scores = self.conv.forward(&self.tdnn.forward(&context).tanh());
        let weights = ops::softmax_axis(&scores, 1);
        let (mean, std) = statistics(x, &weights);
        ops::concatenate_axis(&[&mean, &std], 2)
    }
}

/// The encoder (`speaker_encoder`). The checkpoint names its first layer
/// `blocks.0` and the SE-Res2Net blocks `blocks.1..`; they load as `first`
/// and `layers`.
#[derive(Debug)]
pub(crate) struct SpeakerEncoder {
    pub(crate) first: Tdnn,
    pub(crate) layers: Vec<SeRes2NetBlock>,
    pub(crate) mfa: Tdnn,
    pub(crate) asp: AttentivePooling,
    pub(crate) fc: nn::Conv1d,
    front_end: MelFrontEnd,
}
impl_module_params!(SpeakerEncoder; first, layers, mfa, asp, fc);

impl SpeakerEncoder {
    pub(crate) fn new(config: &SpeakerEncoderConfig) -> Result<Self> {
        let c = config;
        let n = c.enc_channels.len();
        if n < 3 || c.enc_kernel_sizes.len() != n || c.enc_dilations.len() != n {
            return Err(SpeechError::Config(
                "speaker encoder: channels, kernel sizes and dilations need one entry per block, three blocks at least"
                    .into(),
            ));
        }
        if c.enc_res2net_scale < 2 {
            return Err(SpeechError::Config(format!(
                "speaker encoder: enc_res2net_scale must be >= 2, got {}",
                c.enc_res2net_scale
            )));
        }
        let layers = (1..n - 1)
            .map(|i| -> Result<SeRes2NetBlock> {
                let (input, output) = (c.enc_channels[i - 1], c.enc_channels[i]);
                if output <= 0 || output % c.enc_res2net_scale != 0 {
                    return Err(SpeechError::Config(format!(
                        "speaker encoder: block {i} channels ({output}) must be positive and divisible by enc_res2net_scale ({})",
                        c.enc_res2net_scale
                    )));
                }
                let width = output / c.enc_res2net_scale;
                Ok(SeRes2NetBlock {
                    tdnn1: Tdnn::new(input, output, 1, 1)?,
                    res2net_block: Res2Net {
                        blocks: (1..c.enc_res2net_scale)
                            .map(|_| {
                                Tdnn::new(width, width, c.enc_kernel_sizes[i], c.enc_dilations[i])
                            })
                            .collect::<Result<_>>()?,
                    },
                    tdnn2: Tdnn::new(output, output, 1, 1)?,
                    se_block: SqueezeExcitation {
                        conv1: pointwise(output, c.enc_se_channels)?,
                        conv2: pointwise(c.enc_se_channels, output)?,
                    },
                })
            })
            .collect::<Result<_>>()?;
        let last = c.enc_channels[n - 1];
        let front_end = MelFrontEnd::new(&BigVGANConfig {
            sampling_rate: SPEAKER_SAMPLE_RATE as i32,
            n_fft: 1024,
            hop_size: 256,
            win_size: 1024,
            num_mels: c.mel_dim,
            fmin: 0,
            fmax: Some(12_000),
            ..BigVGANConfig::default()
        })?;
        Ok(Self {
            first: Tdnn::new(
                c.mel_dim,
                c.enc_channels[0],
                c.enc_kernel_sizes[0],
                c.enc_dilations[0],
            )?,
            layers,
            mfa: Tdnn::new(
                c.enc_channels[1..n - 1].iter().sum(),
                last,
                c.enc_kernel_sizes[n - 1],
                c.enc_dilations[n - 1],
            )?,
            asp: AttentivePooling {
                tdnn: Tdnn::new(last * 3, c.enc_attention_channels, 1, 1)?,
                conv: pointwise(c.enc_attention_channels, last)?,
            },
            fc: pointwise(last * 2, c.enc_dim)?,
            front_end,
        })
    }

    /// The checkpoint's `speaker_encoder.*` tensors under this module's
    /// names: `blocks.0` as `first`, `blocks.{i}` as `layers.{i - 1}`.
    pub(crate) fn rename(tensors: HashMap<String, Array>) -> HashMap<String, Array> {
        tensors
            .into_iter()
            .map(|(key, value)| {
                let key = match key.strip_prefix("speaker_encoder.blocks.") {
                    Some(rest) => {
                        let (index, tail) = rest.split_once('.').unwrap_or((rest, ""));
                        match index.parse::<usize>() {
                            Ok(0) => format!("speaker_encoder.first.{tail}"),
                            Ok(i) => format!("speaker_encoder.layers.{}.{tail}", i - 1),
                            Err(_) => key,
                        }
                    }
                    None => key,
                };
                (key, value)
            })
            .collect()
    }

    /// The speaker embedding `[dim]` of mono `audio` at 24 kHz.
    pub(crate) fn embed(
        &self,
        audio: &[f32],
        dtype: pmetal_runtime::compat::Dtype,
    ) -> Result<Array> {
        let wave = Array::from_f32_slice(audio, &[audio.len() as i32]);
        // [1, mels, frames] -> [1, frames, mels]
        let mel = self
            .front_end
            .forward(&wave)?
            .transpose_axes(&[0, 2, 1])
            .as_dtype(dtype);
        let mut h = self.first.forward(&mel);
        let mut outputs = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            h = layer.forward(&h);
            outputs.push(h.clone());
        }
        let h = self.mfa.forward(&ops::concatenate_owned_axis(&outputs, 2));
        let pooled = self.asp.forward(&h);
        Ok(self.fc.forward(&pooled).reshape(&[-1]))
    }
}

#[cfg(test)]
mod tests {
    use super::{SpeakerEncoder, SpeakerEncoderConfig};
    use pmetal_models::loader::{LoadPolicy, assign_weights};
    use pmetal_runtime::compat::{Array, Dtype};
    use pmetal_runtime::impl_module_params;
    use std::collections::HashMap;

    /// The encoder under its checkpoint prefix, as a model holds it.
    #[derive(Debug)]
    struct Holder {
        speaker_encoder: SpeakerEncoder,
    }
    impl_module_params!(Holder; speaker_encoder);

    /// `tests/fixtures/qwen3_tts_speaker.safetensors`: a tiny seeded encoder
    /// (16 mel bins, scale 4) dumped from the reference `qwen_tts` package
    /// with its convolutions in the MLX conversion's layout, a second of
    /// random audio, its mel features and its embedding.
    #[test]
    fn speaker_embedding_matches_reference() {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/qwen3_tts_speaker.safetensors");
        let bytes = std::fs::read(&path).expect("fixture");
        let st = safetensors::SafeTensors::deserialize(&bytes).expect("safetensors");
        let (_, meta) = safetensors::SafeTensors::read_metadata(&bytes).expect("metadata");
        let read = |key: &str| -> (Vec<i32>, Vec<f32>) {
            let view = st.tensor(key).expect(key);
            let shape = view.shape().iter().map(|&d| d as i32).collect();
            let data = view
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            (shape, data)
        };
        let config: SpeakerEncoderConfig =
            serde_json::from_str(&meta.metadata().as_ref().expect("metadata")["config"])
                .expect("config");
        let tensors: HashMap<String, Array> = st
            .names()
            .into_iter()
            .filter(|k| k.starts_with("speaker_encoder."))
            .map(|k| {
                let (shape, data) = read(k);
                (k.to_owned(), Array::from_f32_slice(&data, &shape))
            })
            .collect();
        let mut holder = Holder {
            speaker_encoder: SpeakerEncoder::new(&config).expect("encoder"),
        };
        assign_weights(
            &mut holder,
            SpeakerEncoder::rename(tensors),
            &LoadPolicy::strict(),
        )
        .expect("load every tensor");

        let (_, audio) = read("audio");
        let (_, expected) = read("embedding");
        let embedding = holder
            .speaker_encoder
            .embed(&audio, Dtype::Float32)
            .expect("embed");
        let got = embedding.as_dtype(Dtype::Float32);
        let got = got.as_slice::<f32>();
        assert_eq!(got.len(), expected.len());
        let diff = got
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff < 1e-3,
            "the speaker embedding differs from the reference by {diff}"
        );
    }
}
