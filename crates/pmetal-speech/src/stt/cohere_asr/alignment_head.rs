//! Built-in dual alignment heads for Cohere Transcribe 2.0.
//!
//! Runs strictly in Float32 (`_keep_in_fp32_modules_strict = ["alignment_head"]`):
//! - `CtcHead`: 80 ms word-timestamp CTC head (`aux_ctc.heads.<layer>.net.1`)
//! - `WordBoundaryHead`: 10 ms spectrogram-frame dilated Conv1d + GroupNorm
//!   head (`aux_ctc.boundary_head`)

use super::config::{CohereAlignmentHeadConfig, CohereAsrConfig};
use super::encoder::apply_activation;
use crate::error::Result;
use pmetal_runtime::compat::{Array, Dtype, Param, nn, ops};
use pmetal_runtime::impl_module_params;

/// CTC word-timestamp head (`[1, T_enc, vocab_size]`), running in Float32.
#[derive(Debug)]
pub(crate) struct CtcHead {
    pub(crate) weight: Param<Array>,
    pub(crate) bias: Param<Array>,
}
impl_module_params!(CtcHead; weight, bias);

impl CtcHead {
    fn new(encoder_hidden: i32, vocab_size: i32) -> Self {
        Self {
            weight: Param::new(Array::zeros(&[vocab_size, encoder_hidden], Dtype::Float32)),
            bias: Param::new(Array::zeros(&[vocab_size], Dtype::Float32)),
        }
    }

    pub(crate) fn forward(&self, enc_state: &Array) -> Array {
        let x = enc_state.as_dtype(Dtype::Float32);
        let w = self.weight.value.as_dtype(Dtype::Float32);
        let b = self.bias.value.as_dtype(Dtype::Float32);
        x.matmul(&w.t()).add(&b)
    }
}

/// GroupNorm with `num_groups = 1` over `(T, C)` on `[B, T, C]` in Float32.
#[derive(Debug)]
pub(crate) struct SingleGroupNorm1d {
    pub(crate) weight: Param<Array>,
    pub(crate) bias: Param<Array>,
    eps: f32,
}
impl_module_params!(SingleGroupNorm1d; weight, bias);

impl SingleGroupNorm1d {
    fn new(channels: i32, eps: f32) -> Self {
        Self {
            weight: Param::new(Array::ones(&[channels], Dtype::Float32)),
            bias: Param::new(Array::zeros(&[channels], Dtype::Float32)),
            eps,
        }
    }

    fn forward(&self, x: &Array) -> Array {
        let x = x.as_dtype(Dtype::Float32);
        let mean = x.mean_axes(&[1, 2], true);
        let centered = x.subtract(&mean);
        let var = centered.square().mean_axes(&[1, 2], true);
        let inv_std = var.add(&Array::from_f32(self.eps)).rsqrt();
        let w = self.weight.value.as_dtype(Dtype::Float32);
        let b = self.bias.value.as_dtype(Dtype::Float32);
        centered.multiply(&inv_std).multiply(&w).add(&b)
    }
}

/// Dilated residual block of the 10 ms word-boundary head (`aux_ctc.boundary_head.blocks.N`).
#[derive(Debug)]
pub(crate) struct WordBoundaryBlock {
    pub(crate) norm: SingleGroupNorm1d,
    pub(crate) conv: nn::Conv1d,
    pub(crate) pw: nn::Conv1d,
    act: String,
}
impl_module_params!(WordBoundaryBlock; norm, conv, pw);

impl WordBoundaryBlock {
    fn new(config: &CohereAlignmentHeadConfig, dilation: i32) -> Result<Self> {
        let h = config.hidden_size;
        let k = config.kernel_size;
        let pad = dilation * (k / 2);
        Ok(Self {
            norm: SingleGroupNorm1d::new(h, 1e-5),
            conv: nn::Conv1dBuilder::new(h, h, k)
                .dilation(dilation)
                .padding(pad)
                .bias(true)
                .build()?,
            pw: nn::Conv1dBuilder::new(h, h, 1).bias(true).build()?,
            act: config.hidden_act.clone(),
        })
    }

    fn forward(&self, hidden_states: &Array) -> Array {
        let h = self.norm.forward(hidden_states);
        let h = self.conv.forward(&h);
        let h = apply_activation(&h, &self.act);
        let h = self.pw.forward(&h);
        hidden_states.add(&h)
    }
}

/// 10 ms spectrogram-frame word-boundary head (`aux_ctc.boundary_head`).
#[derive(Debug)]
pub(crate) struct WordBoundaryHead {
    pub(crate) enc_proj: nn::Linear,
    pub(crate) sub: Param<Array>,
    pub(crate) mel_proj: nn::Conv1d,
    pub(crate) blocks: Vec<WordBoundaryBlock>,
    pub(crate) out: nn::Conv1d,
    subsampling_factor: i32,
}
impl_module_params!(WordBoundaryHead; enc_proj, sub, mel_proj, blocks, out);

impl WordBoundaryHead {
    fn new(config: &CohereAsrConfig, head_cfg: &CohereAlignmentHeadConfig) -> Result<Self> {
        let enc_hidden = config.encoder_config.hidden_size;
        let sub_factor = config.encoder_config.subsampling_factor;
        let h = head_cfg.hidden_size;
        let n_mels = config.encoder_config.num_mel_bins;
        let blocks = head_cfg
            .word_boundary_dilations
            .iter()
            .map(|&d| WordBoundaryBlock::new(head_cfg, d))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            enc_proj: nn::LinearBuilder::new(enc_hidden, h).bias(true).build()?,
            sub: Param::new(Array::zeros(&[sub_factor, h], Dtype::Float32)),
            mel_proj: nn::Conv1dBuilder::new(n_mels, h, 5)
                .padding(2)
                .bias(true)
                .build()?,
            blocks,
            out: nn::Conv1dBuilder::new(h, 2, 1).bias(true).build()?,
            subsampling_factor: sub_factor,
        })
    }

    /// Compute `[B, T_mel, 2]` word-start & word-end logits in Float32.
    pub(crate) fn forward(&self, enc_state: &Array, mel_features: &Array) -> Array {
        let enc_f32 = enc_state.as_dtype(Dtype::Float32);
        let mel_f32 = mel_features.as_dtype(Dtype::Float32);
        let b = mel_f32.dim(0);
        let t_mel = mel_f32.dim(1);
        let t_enc = enc_f32.dim(1);
        let h_dim = self.sub.value.dim(1);

        let enc_proj = self
            .enc_proj
            .forward(&enc_f32)
            .reshape(&[b, t_enc, 1, h_dim]);
        let sub = self.sub.value.as_dtype(Dtype::Float32).reshape(&[
            1,
            1,
            self.subsampling_factor,
            h_dim,
        ]);
        let mut h = enc_proj
            .add(&sub)
            .reshape(&[b, t_enc * self.subsampling_factor, h_dim]);

        let upsampled_len = h.dim(1);
        if upsampled_len < t_mel {
            h = ops::pad(
                &h,
                &[(0, 0), (0, t_mel - upsampled_len), (0, 0)],
                None,
                None,
            );
        } else if upsampled_len > t_mel {
            h = h.slice(&[0, 0, 0], &[b, t_mel, h_dim]);
        }

        let mel_proj = self.mel_proj.forward(&mel_f32);
        h = h.add(&mel_proj);

        for block in &self.blocks {
            h = block.forward(&h);
        }
        self.out.forward(&h)
    }
}

/// Combined CTC + word-boundary alignment head (`alignment_head`).
#[derive(Debug)]
pub(crate) struct CohereAlignmentHead {
    pub(crate) ctc: CtcHead,
    pub(crate) boundary: WordBoundaryHead,
    pub(crate) word_timestamp_layer: usize,
    pub(crate) word_boundary_layer: usize,
}
impl_module_params!(CohereAlignmentHead; ctc, boundary);

impl CohereAlignmentHead {
    pub(crate) fn new(
        config: &CohereAsrConfig,
        head_cfg: &CohereAlignmentHeadConfig,
    ) -> Result<Self> {
        Ok(Self {
            ctc: CtcHead::new(config.encoder_config.hidden_size, head_cfg.vocab_size),
            boundary: WordBoundaryHead::new(config, head_cfg)?,
            word_timestamp_layer: head_cfg.word_timestamp_layer,
            word_boundary_layer: head_cfg.word_boundary_layer,
        })
    }
}
