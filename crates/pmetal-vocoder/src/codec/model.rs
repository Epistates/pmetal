//! The Qwen3-TTS 12 Hz codec decoder and its stream.

use super::config::Qwen3TtsCodecConfig;
use super::layers::{
    AttentionShape, CausalConv, CausalTransConv, ConvNeXtBlock, DecoderBlock, DecoderBlockState,
    KvWindow, TransformerLayer, load_linear, load_vector,
};
use crate::checkpoint;
use crate::config::ActivationType;
use crate::error::{Result, VocoderError};
use crate::nn::{Conv1dConfig, PeriodicActivation, StateDict};
use pmetal_runtime::compat::{Array, Dtype, Linear, fast, ops};
use std::path::Path;

/// Codebook entries are `embedding_sum / max(cluster_usage, EPSILON)`.
const CLUSTER_USAGE_EPSILON: f32 = 1e-5;

/// Frames decoded per step by [`Qwen3TtsCodec::decode`]: bounds the attention
/// mask and activations of a long clip without changing the result.
const DECODE_CHUNK_FRAMES: i32 = 256;

/// The decoder of the Qwen3-TTS 12 Hz speech tokenizer: 16 codebook indices
/// per 80 ms frame in, 24 kHz mono audio out.
///
/// A residual vector quantizer (one semantic codebook, the rest acoustic)
/// turns each frame's codes into a vector; a causal convolution and a
/// sliding-window causal transformer contextualise the frames; two ConvNeXt
/// stages and four SnakeBeta upsampling blocks turn them into samples.
///
/// Every layer is causal, so [`Qwen3TtsCodec::stream`] decodes a clip frame by
/// frame as the codes are generated, with the same output as decoding it
/// whole. (The reference implementation's chunked decode re-decodes a few
/// frames of left context instead, which only approximates the whole-clip
/// result, because the transformer's receptive field spans hundreds of
/// frames.)
#[derive(Debug)]
pub struct Qwen3TtsCodec {
    config: Qwen3TtsCodecConfig,
    sample_rate: i32,
    /// Every codebook with its group's output projection folded in, flattened
    /// to `[num_quantizers * codebook_size, codebook_dim]`.
    codebook_table: Array,
    pre_conv: CausalConv,
    input_proj: Linear,
    layers: Vec<TransformerLayer>,
    norm: Array,
    output_proj: Linear,
    upsample: Vec<(CausalTransConv, ConvNeXtBlock)>,
    decoder_in: CausalConv,
    blocks: Vec<DecoderBlock>,
    decoder_act: PeriodicActivation,
    decoder_out: CausalConv,
}

impl Qwen3TtsCodec {
    /// Build the decoder from a state dict in the reference's naming (the
    /// tokenizer checkpoint's `decoder.*` tensors with the prefix stripped).
    /// Loading is strict: every tensor must be used, except the quantizer's
    /// input projections, which only the encoder needs.
    pub fn from_state_dict(
        config: Qwen3TtsCodecConfig,
        sample_rate: i32,
        mut sd: StateDict,
    ) -> Result<Self> {
        let c = &config;
        let shape = attention_shape(c);
        let codebook_table = load_codebooks(&mut sd, c)?;
        let pre_conv = CausalConv::load(
            &mut sd,
            "pre_conv",
            Conv1dConfig::new(c.codebook_dim, c.latent_dim, 3),
        )?;
        let input_proj = load_linear(
            &mut sd,
            "pre_transformer.input_proj",
            c.latent_dim,
            c.hidden_size,
            true,
        )?;
        let layers = (0..c.num_hidden_layers)
            .map(|i| {
                TransformerLayer::load(
                    &mut sd,
                    &format!("pre_transformer.layers.{i}"),
                    c.hidden_size,
                    c.intermediate_size,
                    shape,
                    c.attention_bias,
                )
            })
            .collect::<Result<_>>()?;
        let norm = load_vector(&mut sd, "pre_transformer.norm.weight", c.hidden_size)?;
        let output_proj = load_linear(
            &mut sd,
            "pre_transformer.output_proj",
            c.hidden_size,
            c.latent_dim,
            true,
        )?;
        let upsample = c
            .upsampling_ratios
            .iter()
            .enumerate()
            .map(|(i, &factor)| {
                let prefix = format!("upsample.{i}");
                Ok((
                    CausalTransConv::load(
                        &mut sd,
                        &format!("{prefix}.0"),
                        c.latent_dim,
                        c.latent_dim,
                        factor,
                        factor,
                    )?,
                    ConvNeXtBlock::load(&mut sd, &format!("{prefix}.1"), c.latent_dim)?,
                ))
            })
            .collect::<Result<_>>()?;
        let decoder_in = CausalConv::load(
            &mut sd,
            "decoder.0",
            Conv1dConfig::new(c.latent_dim, c.decoder_dim, 7),
        )?;
        let blocks = c
            .upsample_rates
            .iter()
            .enumerate()
            .map(|(i, &rate)| {
                DecoderBlock::load(
                    &mut sd,
                    &format!("decoder.{}", i + 1),
                    c.decoder_dim >> i,
                    rate,
                )
            })
            .collect::<Result<_>>()?;
        let last = c.upsample_rates.len() + 1;
        let out_dim = c.decoder_out_dim();
        let mut decoder_act = PeriodicActivation::new(ActivationType::SnakeBeta, out_dim, true)?;
        decoder_act.load_state(&mut sd, &format!("decoder.{last}"))?;
        let decoder_out = CausalConv::load(
            &mut sd,
            &format!("decoder.{}", last + 1),
            Conv1dConfig::new(out_dim, 1, 7),
        )?;
        sd.finish()?;
        Ok(Self {
            config,
            sample_rate,
            codebook_table,
            pre_conv,
            input_proj,
            layers,
            norm,
            output_proj,
            upsample,
            decoder_in,
            blocks,
            decoder_act,
            decoder_out,
        })
    }

    /// Load the decoder from a speech tokenizer directory: its `config.json`
    /// and `model.safetensors` (the encoder's tensors are skipped).
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let config_path = dir.join("config.json");
        let json = std::fs::read_to_string(&config_path)
            .map_err(|e| VocoderError::Config(format!("{}: {e}", config_path.display())))?;
        let (config, sample_rate) = Qwen3TtsCodecConfig::from_tokenizer_json(&json)?;
        let mut all = checkpoint::load_safetensors(&dir.join("model.safetensors"))?;
        let decoder = all.split_prefix("decoder");
        Self::from_state_dict(config, sample_rate, decoder)
    }

    /// Load the decoder of a Qwen3-TTS model: `model_id` is a local model
    /// directory or a Hugging Face repository id (such as
    /// `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`), whose `speech_tokenizer/`
    /// holds the codec. The files come through `pmetal-hub`, pinned to the
    /// commit of the first file fetched.
    pub async fn from_pretrained_with(
        model_id: &str,
        options: &pmetal_hub::DownloadOptions,
    ) -> Result<Self> {
        let local = Path::new(model_id);
        if local.is_dir() {
            return Self::from_dir(&local.join("speech_tokenizer"));
        }
        let fail = |file: &str, e: &dyn std::fmt::Display| {
            VocoderError::Hub(format!("{model_id}: {file}: {e}"))
        };
        let config_file = "speech_tokenizer/config.json";
        let config_path = pmetal_hub::download_file_with(model_id, config_file, options)
            .await
            .map_err(|e| fail(config_file, &e))?;
        let dir = config_path.parent().ok_or_else(|| {
            VocoderError::Hub(format!("{model_id}: no speech_tokenizer directory"))
        })?;
        let mut pinned = options.clone();
        if let Some(commit) = dir
            .parent()
            .and_then(Path::file_name)
            .and_then(|n| n.to_str())
        {
            pinned.revision = Some(commit.to_owned());
        }
        let weights_file = "speech_tokenizer/model.safetensors";
        pmetal_hub::download_file_with(model_id, weights_file, &pinned)
            .await
            .map_err(|e| fail(weights_file, &e))?;
        Self::from_dir(dir)
    }

    /// The model's settings.
    pub fn config(&self) -> &Qwen3TtsCodecConfig {
        &self.config
    }

    /// Output sample rate in Hz.
    pub fn sample_rate(&self) -> i32 {
        self.sample_rate
    }

    /// Audio samples per codec frame (1920 at 24 kHz: 12.5 frames a second).
    pub fn samples_per_frame(&self) -> i32 {
        self.config.samples_per_frame()
    }

    /// Codebooks per frame.
    pub fn num_quantizers(&self) -> i32 {
        self.config.num_quantizers
    }

    /// Decode `codes` (`[batch, num_quantizers, frames]`, integer indices)
    /// to audio `[batch, frames * samples_per_frame]` in `[-1, 1]`.
    pub fn decode(&self, codes: &Array) -> Result<Array> {
        self.check_codes(codes)?;
        let frames = codes.dim(2);
        let mut stream = self.stream(codes.dim(0));
        let mut pieces = Vec::new();
        let mut start = 0;
        while start < frames {
            let end = (start + DECODE_CHUNK_FRAMES).min(frames);
            pieces.push(stream.push(&ops::slice_axis(codes, 2, start, end))?);
            start = end;
        }
        Ok(match pieces.len() {
            0 => ops::zeros(&[codes.dim(0), 0], Dtype::Float32),
            _ => ops::concatenate_owned_axis(&pieces, 1),
        })
    }

    /// Start decoding a clip of `batch` parallel signals piece by piece.
    pub fn stream(&self, batch: i32) -> Qwen3TtsCodecStream<'_> {
        Qwen3TtsCodecStream {
            model: self,
            batch,
            state: StreamState::new(self),
        }
    }

    fn check_codes(&self, codes: &Array) -> Result<()> {
        if codes.ndim() != 3 || codes.dim(1) != self.config.num_quantizers {
            return Err(VocoderError::ShapeMismatch {
                expected: vec![-1, self.config.num_quantizers, -1],
                actual: codes.shape().to_vec(),
            });
        }
        Ok(())
    }

    /// Sum of each frame's codebook vectors, projected: `[batch, n, codebook_dim]`.
    fn dequantize(&self, codes: &Array) -> Array {
        let (batch, q, n) = (codes.dim(0), codes.dim(1), codes.dim(2));
        let offsets: Vec<i32> = (0..q).map(|i| i * self.config.codebook_size).collect();
        let offsets = Array::from_i32_slice(&offsets).reshape(&[1, q, 1]);
        let rows = codes.as_dtype(Dtype::Int32).add(&offsets).reshape(&[-1]);
        ops::take_axis(&self.codebook_table, &rows, 0)
            .reshape(&[batch, q, n, self.config.codebook_dim])
            .sum_axis(1, false)
    }

    fn forward(&self, codes: &Array, state: &mut StreamState) -> Result<Array> {
        let c = &self.config;
        let shape = attention_shape(c);
        let n = codes.dim(2);
        let h = self
            .pre_conv
            .forward(&self.dequantize(codes), &mut state.pre_conv)?;
        let mut h = self.input_proj.forward(&h);
        for (layer, cache) in self.layers.iter().zip(&mut state.kv) {
            h = layer.forward(&h, shape, state.frames, cache);
        }
        state.frames += n;
        let mut h = self
            .output_proj
            .forward(&fast::rms_norm(&h, &self.norm, c.rms_norm_eps));
        for ((up, convnext), (up_state, convnext_state)) in
            self.upsample.iter().zip(&mut state.upsample)
        {
            h = up.forward(&h, up_state)?;
            h = convnext.forward(&h, convnext_state)?;
        }
        let mut h = self.decoder_in.forward(&h, &mut state.decoder_in)?;
        for (block, block_state) in self.blocks.iter().zip(&mut state.blocks) {
            h = block.forward(&h, block_state)?;
        }
        let wav = self
            .decoder_out
            .forward(&self.decoder_act.forward(&h)?, &mut state.decoder_out)?;
        let (lo, hi) = (Array::from_f32(-1.0), Array::from_f32(1.0));
        Ok(ops::clip(&wav, Some(&lo), Some(&hi)).reshape(&[codes.dim(0), -1]))
    }
}

fn attention_shape(c: &Qwen3TtsCodecConfig) -> AttentionShape {
    AttentionShape {
        heads: c.num_attention_heads,
        kv_heads: c.num_key_value_heads,
        head_dim: c.head_dim(),
        window: c.sliding_window,
        rope_theta: c.rope_theta,
        eps: c.rms_norm_eps,
    }
}

/// The quantizer's codebooks, each divided by its cluster usage and projected
/// by its group's 1x1 output convolution (the semantic codebook by
/// `rvq_first`'s, the acoustic ones by `rvq_rest`'s), stacked into one table.
fn load_codebooks(sd: &mut StateDict, c: &Qwen3TtsCodecConfig) -> Result<Array> {
    let half = c.codebook_dim / 2;
    let mut tables = Vec::with_capacity(c.num_quantizers as usize);
    for (group, count) in [("rvq_first", 1), ("rvq_rest", c.num_quantizers - 1)] {
        let prefix = format!("quantizer.{group}");
        // Only the encoder projects into the codebooks.
        sd.take_shaped(
            &format!("{prefix}.input_proj.weight"),
            &[half, c.codebook_dim, 1],
        )?;
        let projection = sd
            .take_shaped(
                &format!("{prefix}.output_proj.weight"),
                &[c.codebook_dim, half, 1],
            )?
            .reshape(&[c.codebook_dim, half])
            .transpose_axes(&[1, 0]);
        for i in 0..count {
            let key = |name: &str| format!("{prefix}.vq.layers.{i}._codebook.{name}");
            let usage = sd.take_shaped(&key("cluster_usage"), &[c.codebook_size])?;
            let sum = sd.take_shaped(&key("embedding_sum"), &[c.codebook_size, half])?;
            let floor = Array::from_f32(CLUSTER_USAGE_EPSILON);
            let usage = ops::maximum(&usage, &floor).reshape(&[c.codebook_size, 1]);
            tables.push(sum.divide(&usage).matmul(&projection));
        }
    }
    let table = ops::concatenate_owned_axis(&tables, 0);
    table.eval();
    Ok(table)
}

/// Everything a stream carries between pieces, mirroring the model's layers.
#[derive(Debug)]
struct StreamState {
    /// Frames decoded so far (the next frame's position).
    frames: i32,
    pre_conv: Option<Array>,
    kv: Vec<KvWindow>,
    upsample: Vec<(Option<Array>, Option<Array>)>,
    decoder_in: Option<Array>,
    blocks: Vec<DecoderBlockState>,
    decoder_out: Option<Array>,
}

impl StreamState {
    fn new(model: &Qwen3TtsCodec) -> Self {
        Self {
            frames: 0,
            pre_conv: None,
            kv: model.layers.iter().map(|_| KvWindow::default()).collect(),
            upsample: model.upsample.iter().map(|_| (None, None)).collect(),
            decoder_in: None,
            blocks: model
                .blocks
                .iter()
                .map(|_| DecoderBlockState::default())
                .collect(),
            decoder_out: None,
        }
    }

    fn arrays(&self) -> Vec<&Array> {
        let mut out: Vec<&Array> = Vec::new();
        out.extend(&self.pre_conv);
        for kv in &self.kv {
            out.extend(kv.arrays());
        }
        for (a, b) in &self.upsample {
            out.extend(a);
            out.extend(b);
        }
        out.extend(&self.decoder_in);
        for block in &self.blocks {
            out.extend(block.arrays());
        }
        out.extend(&self.decoder_out);
        out
    }
}

/// A clip being decoded piece by piece, as its codes are generated.
///
/// Each [`push`](Self::push) returns the audio of the frames it was given;
/// the concatenation of every push equals [`Qwen3TtsCodec::decode`] on the
/// whole clip. There is no lookahead, so nothing is held back and there is
/// nothing to flush.
#[derive(Debug)]
pub struct Qwen3TtsCodecStream<'a> {
    model: &'a Qwen3TtsCodec,
    batch: i32,
    state: StreamState,
}

impl Qwen3TtsCodecStream<'_> {
    /// Frames decoded so far.
    pub fn frames(&self) -> i32 {
        self.state.frames
    }

    /// Decode the next `codes` (`[batch, num_quantizers, n]`), giving
    /// `[batch, n * samples_per_frame]` samples. The result and the stream's
    /// state are evaluated before returning.
    pub fn push(&mut self, codes: &Array) -> Result<Array> {
        self.model.check_codes(codes)?;
        if codes.dim(0) != self.batch {
            return Err(VocoderError::ShapeMismatch {
                expected: vec![self.batch, self.model.config.num_quantizers, -1],
                actual: codes.shape().to_vec(),
            });
        }
        if codes.dim(2) == 0 {
            return Ok(ops::zeros(&[self.batch, 0], Dtype::Float32));
        }
        let audio = self.model.forward(codes, &mut self.state)?;
        let mut pending = self.state.arrays();
        pending.push(&audio);
        Array::eval_many(pending);
        Ok(audio)
    }
}
