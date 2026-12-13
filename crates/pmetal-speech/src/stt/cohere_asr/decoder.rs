//! Transformer decoder for Cohere Transcribe 2.0.
//!
//! Matches `CohereAsrV2Decoder` + `CohereAsrV2MultiModalProjector`:
//! - Causal GQA self-attention with per-head QK RMSNorm + NeoX RoPE + KV cache
//! - Bidirectional full-MHA cross-attention with per-head QK RMSNorm, **no RoPE**,
//!   and per-chunk cached encoder K/V
//! - SwiGLU MLP and tied embedding output projection
//! - Async-pipelined greedy decode loop

use super::config::{CohereAsrConfig, CohereDecoderConfig};
use super::encoder::apply_activation;
use crate::error::Result;
use pmetal_cache::kv_cache::{KVCache, KVCacheConfig};
use pmetal_runtime::compat::{Array, fast, nn};
use pmetal_runtime::impl_module_params;

/// Cached projected encoder keys and values (`[B, H, T_enc, D]`) per decoder layer.
#[derive(Debug)]
pub(crate) struct CrossAttentionCache {
    layers: Vec<(Array, Array)>,
}

/// Causal grouped-query self-attention with per-head QK RMSNorm before RoPE.
#[derive(Debug)]
pub(crate) struct DecoderSelfAttention {
    pub(crate) q_proj: nn::Linear,
    pub(crate) k_proj: nn::Linear,
    pub(crate) v_proj: nn::Linear,
    pub(crate) o_proj: nn::Linear,
    pub(crate) q_norm: nn::RmsNorm,
    pub(crate) k_norm: nn::RmsNorm,
    n_heads: i32,
    n_kv_heads: i32,
    head_dim: i32,
    scale: f32,
    rope_theta: f32,
}
impl_module_params!(DecoderSelfAttention; q_proj, k_proj, v_proj, o_proj, q_norm, k_norm);

impl DecoderSelfAttention {
    fn new(config: &CohereDecoderConfig) -> Result<Self> {
        let h = config.hidden_size;
        let n_heads = config.num_attention_heads;
        let n_kv_heads = config.kv_heads();
        let head_dim = config.effective_head_dim();
        let bias = config.attention_bias;
        Ok(Self {
            q_proj: nn::LinearBuilder::new(h, n_heads * head_dim)
                .bias(bias)
                .build()?,
            k_proj: nn::LinearBuilder::new(h, n_kv_heads * head_dim)
                .bias(bias)
                .build()?,
            v_proj: nn::LinearBuilder::new(h, n_kv_heads * head_dim)
                .bias(bias)
                .build()?,
            o_proj: nn::LinearBuilder::new(n_heads * head_dim, h)
                .bias(bias)
                .build()?,
            q_norm: nn::RmsNormBuilder::new(head_dim)
                .eps(config.rms_norm_eps)
                .build()?,
            k_norm: nn::RmsNormBuilder::new(head_dim)
                .eps(config.rms_norm_eps)
                .build()?,
            n_heads,
            n_kv_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            rope_theta: config.rope_theta(),
        })
    }

    fn forward(&self, x: &Array, cache: &mut KVCache, layer_idx: usize) -> Result<Array> {
        let (b, t) = (x.dim(0), x.dim(1));
        let q = self
            .q_norm
            .forward(
                &self
                    .q_proj
                    .forward(x)
                    .reshape(&[b, t, self.n_heads, self.head_dim]),
            )
            .transpose_axes(&[0, 2, 1, 3]);
        let k = self
            .k_norm
            .forward(
                &self
                    .k_proj
                    .forward(x)
                    .reshape(&[b, t, self.n_kv_heads, self.head_dim]),
            )
            .transpose_axes(&[0, 2, 1, 3]);
        let v = self
            .v_proj
            .forward(x)
            .reshape(&[b, t, self.n_kv_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);

        let offset = cache.rope_offset_for(layer_idx);
        let q = fast::rope(&q, self.head_dim, false, self.rope_theta, 1.0, offset);
        let k = fast::rope(&k, self.head_dim, false, self.rope_theta, 1.0, offset);

        let (k, v) = cache.update_and_fetch(layer_idx, &k, &v)?;
        let mask_mode = if t > 1 { "causal" } else { "" };
        let attn = fast::scaled_dot_product_attention(&q, &k, &v, self.scale, mask_mode)
            .transpose_axes(&[0, 2, 1, 3])
            .reshape(&[b, t, self.n_heads * self.head_dim]);
        Ok(self.o_proj.forward(&attn))
    }
}

/// Full-MHA cross-attention over the projected encoder hidden states (no RoPE).
#[derive(Debug)]
pub(crate) struct DecoderCrossAttention {
    pub(crate) q_proj: nn::Linear,
    pub(crate) k_proj: nn::Linear,
    pub(crate) v_proj: nn::Linear,
    pub(crate) o_proj: nn::Linear,
    pub(crate) q_norm: nn::RmsNorm,
    pub(crate) k_norm: nn::RmsNorm,
    n_heads: i32,
    head_dim: i32,
    scale: f32,
}
impl_module_params!(DecoderCrossAttention; q_proj, k_proj, v_proj, o_proj, q_norm, k_norm);

impl DecoderCrossAttention {
    fn new(config: &CohereDecoderConfig) -> Result<Self> {
        let h = config.hidden_size;
        let n_heads = config.num_attention_heads;
        let head_dim = config.effective_head_dim();
        let proj_dim = n_heads * head_dim;
        let bias = config.attention_bias;
        Ok(Self {
            q_proj: nn::LinearBuilder::new(h, proj_dim).bias(bias).build()?,
            k_proj: nn::LinearBuilder::new(h, proj_dim).bias(bias).build()?,
            v_proj: nn::LinearBuilder::new(h, proj_dim).bias(bias).build()?,
            o_proj: nn::LinearBuilder::new(proj_dim, h).bias(bias).build()?,
            q_norm: nn::RmsNormBuilder::new(head_dim)
                .eps(config.rms_norm_eps)
                .build()?,
            k_norm: nn::RmsNormBuilder::new(head_dim)
                .eps(config.rms_norm_eps)
                .build()?,
            n_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
        })
    }

    fn project_kv(&self, enc_hidden: &Array) -> (Array, Array) {
        let (b, t_enc) = (enc_hidden.dim(0), enc_hidden.dim(1));
        let k = self
            .k_norm
            .forward(&self.k_proj.forward(enc_hidden).reshape(&[
                b,
                t_enc,
                self.n_heads,
                self.head_dim,
            ]))
            .transpose_axes(&[0, 2, 1, 3]);
        let v = self
            .v_proj
            .forward(enc_hidden)
            .reshape(&[b, t_enc, self.n_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        (k, v)
    }

    fn forward(&self, x: &Array, k_cross: &Array, v_cross: &Array) -> Array {
        let (b, t) = (x.dim(0), x.dim(1));
        let q = self
            .q_norm
            .forward(
                &self
                    .q_proj
                    .forward(x)
                    .reshape(&[b, t, self.n_heads, self.head_dim]),
            )
            .transpose_axes(&[0, 2, 1, 3]);
        let attn = fast::scaled_dot_product_attention(&q, k_cross, v_cross, self.scale, "")
            .transpose_axes(&[0, 2, 1, 3])
            .reshape(&[b, t, self.n_heads * self.head_dim]);
        self.o_proj.forward(&attn)
    }
}

/// SwiGLU MLP in the decoder.
#[derive(Debug)]
pub(crate) struct DecoderMlp {
    pub(crate) gate_proj: nn::Linear,
    pub(crate) up_proj: nn::Linear,
    pub(crate) down_proj: nn::Linear,
    act: String,
}
impl_module_params!(DecoderMlp; gate_proj, up_proj, down_proj);

impl DecoderMlp {
    fn new(config: &CohereDecoderConfig) -> Result<Self> {
        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let bias = config.mlp_bias;
        Ok(Self {
            gate_proj: nn::LinearBuilder::new(h, inter).bias(bias).build()?,
            up_proj: nn::LinearBuilder::new(h, inter).bias(bias).build()?,
            down_proj: nn::LinearBuilder::new(inter, h).bias(bias).build()?,
            act: config.hidden_act.clone(),
        })
    }

    fn forward(&self, x: &Array) -> Array {
        let gate = apply_activation(&self.gate_proj.forward(x), &self.act);
        let up = self.up_proj.forward(x);
        self.down_proj.forward(&gate.multiply(&up))
    }
}

/// Pre-RMSNorm Transformer decoder layer (`transf_decoder._decoder.layers.N`).
#[derive(Debug)]
pub(crate) struct DecoderLayer {
    pub(crate) self_norm: nn::RmsNorm,
    pub(crate) self_attention: DecoderSelfAttention,
    pub(crate) cross_norm: nn::RmsNorm,
    pub(crate) cross_attention: DecoderCrossAttention,
    pub(crate) ffn_norm: nn::RmsNorm,
    pub(crate) ffn: DecoderMlp,
}
impl_module_params!(
    DecoderLayer;
    self_norm,
    self_attention,
    cross_norm,
    cross_attention,
    ffn_norm,
    ffn
);

impl DecoderLayer {
    fn new(config: &CohereDecoderConfig) -> Result<Self> {
        let rms = || {
            nn::RmsNormBuilder::new(config.hidden_size)
                .eps(config.rms_norm_eps)
                .build()
        };
        Ok(Self {
            self_norm: rms()?,
            self_attention: DecoderSelfAttention::new(config)?,
            cross_norm: rms()?,
            cross_attention: DecoderCrossAttention::new(config)?,
            ffn_norm: rms()?,
            ffn: DecoderMlp::new(config)?,
        })
    }

    fn forward(
        &self,
        hidden_states: &Array,
        self_cache: &mut KVCache,
        cross_kv: &(Array, Array),
        layer_idx: usize,
    ) -> Result<Array> {
        let h = self.self_attention.forward(
            &self.self_norm.forward(hidden_states),
            self_cache,
            layer_idx,
        )?;
        let x = hidden_states.add(&h);

        let h =
            self.cross_attention
                .forward(&self.cross_norm.forward(&x), &cross_kv.0, &cross_kv.1);
        let x = x.add(&h);

        let h = self.ffn.forward(&self.ffn_norm.forward(&x));
        Ok(x.add(&h))
    }
}

/// Cohere ASR v2 Transformer decoder (`transf_decoder._decoder`).
#[derive(Debug)]
pub(crate) struct CohereDecoder {
    pub(crate) token_embedding: nn::Embedding,
    pub(crate) encoder_bridge: nn::Linear,
    pub(crate) layers: Vec<DecoderLayer>,
    pub(crate) final_norm: nn::RmsNorm,
    config: CohereDecoderConfig,
}
impl_module_params!(CohereDecoder; token_embedding, encoder_bridge, layers, final_norm);

impl CohereDecoder {
    pub(crate) fn new(config: &CohereAsrConfig) -> Result<Self> {
        let enc_hidden = config
            .decoder_config
            .encoder_hidden_size
            .unwrap_or(config.encoder_config.hidden_size);
        let dec = &config.decoder_config;
        let layers = (0..dec.num_hidden_layers)
            .map(|_| DecoderLayer::new(dec))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            token_embedding: nn::Embedding::new(dec.vocab_size, dec.hidden_size)?,
            encoder_bridge: nn::LinearBuilder::new(enc_hidden, dec.hidden_size)
                .bias(false)
                .build()?,
            layers,
            final_norm: nn::RmsNormBuilder::new(dec.hidden_size)
                .eps(dec.rms_norm_eps)
                .build()?,
            config: dec.clone(),
        })
    }

    /// Project `encoder_out` once and cache cross-attention K/V for all decoder layers.
    pub(crate) fn prepare_cross_kv(&self, encoder_out: &Array) -> CrossAttentionCache {
        let dtype = self.final_norm.weight.value.dtype();
        let projected = self.encoder_bridge.forward(&encoder_out.as_dtype(dtype));
        let layers = self
            .layers
            .iter()
            .map(|layer| layer.cross_attention.project_kv(&projected))
            .collect();
        CrossAttentionCache { layers }
    }

    /// Run one decoder forward pass for `token_ids` (`[B, seq]`) and return the
    /// last-position logits (`[B, vocab_size]`).
    pub(crate) fn step(
        &self,
        token_ids: &Array,
        self_cache: &mut KVCache,
        cross_cache: &CrossAttentionCache,
    ) -> Result<Array> {
        let mut h = self.token_embedding.forward(token_ids);
        for (idx, layer) in self.layers.iter().enumerate() {
            h = layer.forward(&h, self_cache, &cross_cache.layers[idx], idx)?;
        }
        let h = self.final_norm.forward(&h);
        let (b, n, d) = (h.dim(0), h.dim(1), h.dim(2));
        let last = h.slice(&[0, n - 1, 0], &[b, n, d]);
        Ok(self.token_embedding.as_linear(&last).reshape(&[b, -1]))
    }

    /// Greedy-decode tokens after `prompt_ids` given `encoder_out` (`[1, T_enc, enc_hidden]`).
    ///
    /// Uses async-pipelined token evaluation so the GPU stays busy across steps.
    pub(crate) fn generate(
        &self,
        prompt_ids: &[u32],
        encoder_out: &Array,
        max_new_tokens: usize,
        eos_token_id: u32,
    ) -> Result<Vec<u32>> {
        if prompt_ids.is_empty() || max_new_tokens == 0 {
            return Ok(Vec::new());
        }
        let dtype = self.final_norm.weight.value.dtype();
        let mut self_cache = KVCache::new(
            KVCacheConfig::new(
                self.config.num_hidden_layers as usize,
                prompt_ids.len() + max_new_tokens + 1,
                self.config.kv_heads() as usize,
                self.config.effective_head_dim() as usize,
            )
            .with_dtype(dtype),
        );
        let cross_cache = self.prepare_cross_kv(encoder_out);

        let prompt_i32: Vec<i32> = prompt_ids.iter().map(|&id| id as i32).collect();
        let prompt_arr = Array::from_i32_slice(&prompt_i32).reshape(&[1, -1]);
        let mut token = self
            .step(&prompt_arr, &mut self_cache, &cross_cache)?
            .argmax(-1);
        token.async_eval_ref();

        let mut generated = Vec::new();
        for _ in 0..max_new_tokens {
            let next_in = token.reshape(&[1, 1]);
            let next = self
                .step(&next_in, &mut self_cache, &cross_cache)?
                .argmax(-1);
            next.async_eval_ref();
            let id = token.item_u32();
            if id == eos_token_id {
                break;
            }
            generated.push(id);
            token = next;
        }
        Ok(generated)
    }
}
