//! Forward execution, KV/Mamba cache construction, and streaming generation.

use crate::architectures::EncoderModel;
use crate::decoder_layer::DecoderLayer;
use crate::generation::{GenerationConfig, GenerationOutput};
use crate::traits::ModelConfig;
use pmetal_cache::kv_cache::{
    CacheMode, FusedBatchKVCache, KVCache, KVCacheConfig, MambaCache,
    sanitize_cache_mode_for_config,
};
use pmetal_runtime::compat::{Array, Exception};
use pmetal_runtime::decode::last_token_hidden;

use super::DynamicModel;

impl DynamicModel {
    /// Embed token IDs into hidden states `[B, L, hidden]`, applying any
    /// architecture-specific embedding scale (`Gemma`, `Granite`).
    pub fn embed_tokens(&mut self, input_ids: &Array) -> Result<Array, Exception> {
        use pmetal_runtime::compat::Module;
        match self {
            Self::Llama(m) => Module::forward(&mut m.model.embed_tokens, input_ids),
            Self::Mistral(m) => Module::forward(&mut m.model.embed_tokens, input_ids),
            Self::Qwen2(m) => Module::forward(&mut m.model.embed_tokens, input_ids),
            Self::Qwen3(m) => Module::forward(&mut m.model.embed_tokens, input_ids),
            Self::Phi(m) | Self::Phi4(m) => Ok(m.model.embed_tokens.forward(input_ids)),
            Self::Cohere(m) => Module::forward(&mut m.model.embed_tokens, input_ids),
            Self::Gemma(m) => {
                let scale = m.model.config.embedding_scale();
                Ok(Module::forward(&mut m.model.embed_tokens, input_ids)?.mul_scalar(scale))
            }
            Self::Granite(m) => {
                let scale = m.model.config.embedding_multiplier;
                Ok(Module::forward(&mut m.model.embed_tokens, input_ids)?.mul_scalar(scale))
            }
            Self::Qwen3MoE(m) => Module::forward(&mut m.model.embed_tokens, input_ids),
            other => Err(Exception::custom(format!(
                "embed_tokens pipeline helper is not implemented for {:?}",
                other.architecture()
            ))),
        }
    }

    /// Run a contiguous slice `layer_range` of decoder layers over `hidden`.
    ///
    /// Used by pipeline-parallel execution stages: stage 0 runs
    /// `embed_tokens` + `forward_layer_range(0..k, ...)`, intermediate stages
    /// run `forward_layer_range(k..m, ...)`, and the final stage runs
    /// `forward_layer_range(m..L, ...)` + `apply_final_norm_and_head`.
    pub fn forward_layer_range(
        &mut self,
        hidden: &Array,
        layer_range: std::ops::Range<usize>,
        mask: Option<&Array>,
        mut cache: Option<&mut KVCache>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let mut h = hidden.clone();
        macro_rules! run_range {
            ($layers:expr, $total:expr, $name:literal) => {{
                if layer_range.start > layer_range.end || layer_range.end > $total {
                    return Err(Exception::custom(format!(
                        "forward_layer_range: {:?} out of bounds for {}-layer {}",
                        layer_range, $total, $name
                    )));
                }
                for idx in layer_range {
                    let c = cache.as_deref_mut().map(|c| (c, idx));
                    h = $layers[idx].forward_with_cache(&h, mask, c, positions)?;
                }
                Ok(h)
            }};
        }
        match self {
            Self::Llama(m) => {
                let n = m.model.layers.len();
                run_range!(m.model.layers, n, "Llama")
            }
            Self::Mistral(m) => {
                let n = m.model.layers.len();
                run_range!(m.model.layers, n, "Mistral")
            }
            Self::Qwen2(m) => {
                let n = m.model.layers.len();
                run_range!(m.model.layers, n, "Qwen2")
            }
            Self::Qwen3(m) => {
                let n = m.model.layers.len();
                run_range!(m.model.layers, n, "Qwen3")
            }
            Self::Phi(m) | Self::Phi4(m) => {
                let n = m.model.layers.len();
                run_range!(m.model.layers, n, "Phi")
            }
            Self::Cohere(m) => {
                let n = m.model.layers.len();
                run_range!(m.model.layers, n, "Cohere")
            }
            Self::Gemma(m) => {
                if let Some(layers) = m.model.layers.gemma1.as_mut() {
                    let n = layers.len();
                    run_range!(layers, n, "Gemma")
                } else if let Some(layers) = m.model.layers.gemma2.as_mut() {
                    let n = layers.len();
                    run_range!(layers, n, "Gemma2")
                } else {
                    Err(Exception::custom("Gemma model has no decoder layers"))
                }
            }
            Self::Granite(m) => {
                if m.config.has_mamba_layers() {
                    return Err(Exception::custom(
                        "forward_layer_range does not support Mamba-hybrid Granite configs",
                    ));
                }
                let n = m.model.layers.len();
                run_range!(m.model.layers, n, "Granite")
            }
            Self::Qwen3MoE(m) => {
                let n = m.model.layers.len();
                run_range!(m.model.layers, n, "Qwen3MoE")
            }
            other => Err(Exception::custom(format!(
                "forward_layer_range is not implemented for {:?}",
                other.architecture()
            ))),
        }
    }

    /// Apply the model's final normalization and LM head (tied or untied, plus
    /// architecture-specific logit scaling/softcapping) to hidden states.
    pub fn apply_final_norm_and_head(&mut self, hidden: &Array) -> Result<Array, Exception> {
        use pmetal_runtime::compat::Module;
        match self {
            Self::Llama(m) => {
                let normed = Module::forward(&mut m.model.norm, hidden)?;
                crate::common::project_lm_head(m.lm_head.as_mut(), &m.model.embed_tokens, &normed)
            }
            Self::Mistral(m) => {
                let normed = Module::forward(&mut m.model.norm, hidden)?;
                crate::common::project_lm_head(m.lm_head.as_mut(), &m.model.embed_tokens, &normed)
            }
            Self::Qwen2(m) => {
                let normed = Module::forward(&mut m.model.norm, hidden)?;
                crate::common::project_lm_head(m.lm_head.as_mut(), &m.model.embed_tokens, &normed)
            }
            Self::Qwen3(m) => {
                let normed = Module::forward(&mut m.model.norm, hidden)?;
                crate::common::project_lm_head(m.lm_head.as_mut(), &m.model.embed_tokens, &normed)
            }
            Self::Phi(m) | Self::Phi4(m) => {
                let normed = m.model.norm.forward(hidden)?;
                m.project_logits(&normed)
            }
            Self::Cohere(m) => {
                let normed = Module::forward(&mut m.model.norm, hidden)?;
                let logits = crate::common::project_lm_head(
                    m.lm_head.as_mut(),
                    &m.model.embed_tokens,
                    &normed,
                )?;
                Ok(logits.mul_scalar(m.config.logit_scale))
            }
            Self::Gemma(m) => {
                let normed = m.model.norm.forward(hidden)?;
                let logits = m.model.embed_tokens.as_linear(&normed);
                match m.model.config.final_logit_softcapping {
                    Some(cap) if cap != 0.0 => Ok(pmetal_runtime::nn::softcap(&logits, cap)),
                    _ => Ok(logits),
                }
            }
            Self::Granite(m) => {
                let normed = Module::forward(&mut m.model.norm, hidden)?;
                let logits = crate::common::project_lm_head(
                    m.lm_head.as_mut(),
                    &m.model.embed_tokens,
                    &normed,
                )?;
                Ok(logits.mul_scalar(m.config.logits_scaling.recip()))
            }
            Self::Qwen3MoE(m) => {
                let normed = Module::forward(&mut m.model.norm, hidden)?;
                crate::common::project_lm_head(m.lm_head.as_mut(), &m.model.embed_tokens, &normed)
            }
            other => Err(Exception::custom(format!(
                "apply_final_norm_and_head is not implemented for {:?}",
                other.architecture()
            ))),
        }
    }

    pub fn forward(&mut self, input_ids: &Array, mask: Option<&Array>) -> Result<Array, Exception> {
        dispatch_groups!(self;
            [Llama, Qwen2, Qwen3, Gemma, Mistral, Phi, Phi4, NemotronH, Qwen3Next, Qwen4Exp, Gemma4, Inkling2, MuseGlimmer, Nanbeige, Lfm3, MiniCpm5MoE, Lfm2, Lfm2Moe, Flint, MiniMaxM3, Step5, DeepSeekV4, KimiLinear, Mistral4]
                => |m| m.forward(input_ids, mask),
            [Llama4, Qwen3MoE, Mixtral, Olmoe, Glm4Moe, DeepSeek, Cohere, Granite, GptOss]
                => |m| m.forward(input_ids, mask, None);
            // Text-only: this signature carries no images, so the cross-attention
            // layers are skipped. Image conditioning goes through `as_mllama_mut()`.
            Self::Mllama(m) => m.forward_with_cache(input_ids, mask, None),
            // BERT encoder: forward returns hidden states [batch, seq, hidden], not logits.
            Self::Bert(m) => EncoderModel::forward(m, input_ids, mask),
            // DiffusionGemma is a block-autoregressive discrete-diffusion model.
            Self::DiffusionGemma(_) => Err(Exception::custom(
                "DiffusionGemma has no causal forward(input_ids, mask). Use \
                 DynamicModel::as_diffusion_gemma_mut().generate(...) for block-diffusion \
                 sampling, or forward_hidden() for the encoder trunk.",
            )),
        )
    }

    /// Forward pass with one rotary position per token, `[seq_len]`.
    ///
    /// Sequence packing concatenates several training records into one row.
    /// The block-diagonal mask stops one record attending to another, but
    /// nothing stops the positions running straight through the boundary
    /// unless they are given explicitly, which is what this takes.
    /// [`supports_packed_positions`] answers for the architecture *before* a
    /// caller relies on it.
    ///
    /// Plain RoPE rotates by the difference between positions, so the shift a
    /// packed row introduces cancels inside a sealed-off block. What it does
    /// reach is everything reading the absolute position — Llama 4's attention
    /// temperature tuning, Phi-3's LongRoPE table selection — and positions
    /// running past the trained window. `tests/packed_positions.rs` holds
    /// every architecture to the equivalence this is for.
    ///
    /// [`supports_packed_positions`]: Self::supports_packed_positions
    pub fn forward_with_positions(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        dispatch_groups!(self;
            [
                Llama, Llama4, Qwen2, Qwen3, Qwen3MoE, Mixtral, Olmoe, Glm4Moe, Qwen3Next, Gemma, Gemma4,
                Mistral, Phi, Phi4, DeepSeek, Cohere, Granite, NemotronH, GptOss, Mllama,
                MuseGlimmer, Nanbeige, Lfm3, MiniCpm5MoE, Lfm2, Lfm2Moe, Flint, MiniMaxM3, Step5
            ] => |m| m.forward_with_positions(input_ids, mask, positions);
            // BERT / DiffusionGemma / Qwen4Exp are not packed-position causal LMs.
            other => Err(Exception::custom(format!(
                "forward_with_positions is not implemented for {other:?}; \
                 check supports_packed_positions() before calling"
            ))),
        )
    }

    /// Forward conditioned on **already projected** vision features,
    /// `[batch · images · tiles, patches, hidden]`.
    ///
    /// Raw pixels do not come through here. Mllama's tower needs its
    /// processor's tile geometry — `aspect_ratio_ids` and `aspect_ratio_mask`
    /// — which no uniform batch shape carries;
    /// [`as_mllama_mut`](Self::as_mllama_mut) plus
    /// `prepare_cross_attention` is the path that runs the tower from pixels.
    /// This is the adapter-training shape, where the features are computed
    /// once and reused.
    ///
    /// Errors for an architecture with no cross-attention rather than
    /// quietly running text-only, which is the difference between a VLM run
    /// that failed and one that trained on nothing it was given.
    pub fn forward_with_cross_states(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cross_states: &Array,
    ) -> Result<Array, Exception> {
        match self {
            Self::Mllama(m) => {
                let hidden = m.config.text_config.llama.hidden_size;
                let last = cross_states.shape().last().copied().unwrap_or(0);
                if last != hidden {
                    return Err(Exception::custom(format!(
                        "cross states must already be projected to the text hidden size \
                         ({hidden}), got a last dimension of {last}. Run the vision tower \
                         through as_mllama_mut().prepare_cross_attention(..) first."
                    )));
                }
                let cross = crate::architectures::mllama::CrossAttentionInputs {
                    states: cross_states.clone(),
                    mask: None,
                    full_text_row_mask: None,
                };
                m.forward_full(input_ids, Some(&cross), mask, None)
            }
            other => Err(Exception::custom(format!(
                "{other:?} has no cross-attention layers, so there is nothing for vision \
                 features to condition; check supports_cross_attention() before calling"
            ))),
        }
    }

    /// Forward pass returning last-layer hidden states `[batch, seq, hidden]`
    /// — the pre-lm-head representation used for sentence embeddings and
    /// `/v1/embeddings`-style pooling endpoints.
    ///
    /// Coverage: every dense decoder arch whose `ForCausalLM` wraps a
    /// `pub model: *Model` field routes through that inner trunk. BERT's
    /// canonical `forward` already returns hidden states so it's a
    /// pass-through (its `mask` is a padding mask, see
    /// [`takes_padding_mask`](Self::takes_padding_mask)).
    pub fn forward_hidden(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
    ) -> Result<Array, Exception> {
        dispatch_groups!(self;
            [Llama, Qwen2, Qwen3Next, Qwen4Exp, Mistral, Gemma, MuseGlimmer, Nanbeige, Lfm3, MiniCpm5MoE, Lfm2, Lfm2Moe, Flint, MiniMaxM3, Step5, DeepSeekV4]
                => |m| m.model.forward(input_ids, mask),
            [Llama4, Qwen3, Qwen3MoE, DeepSeek, Cohere, Granite, GptOss]
                => |m| m.model.forward(input_ids, mask, None),
            [Gemma4, Phi, Phi4]
                => |m| m.model.forward_with_cache(input_ids, mask, None);
            Self::Mixtral(m) => m.model.forward_with_capture(input_ids, mask, None, None, None),
            Self::Olmoe(m) => m.model.forward_with_capture(input_ids, mask, None, None, None),
            Self::Glm4Moe(m) => m.model.forward_with_capture(input_ids, mask, None, None, None),
            Self::NemotronH(m) => m.backbone.forward(input_ids, mask),
            Self::Bert(m) => EncoderModel::forward(m, input_ids, mask),
            // DiffusionGemma: the causal encoder trunk is the pre-LM-head representation.
            Self::DiffusionGemma(m) => m.encode_hidden(input_ids),
            // Text-only trunk, as for `forward`.
            Self::Mllama(m) => m.forward_hidden(input_ids, mask),
            Self::Inkling2(m) => m.forward_hidden(input_ids, mask, None, None),
            Self::KimiLinear(m) => m.model.forward(input_ids, mask, None, None),
            Self::Mistral4(m) => m.model.forward_with_cache(input_ids, mask, None, None),
        )
    }

    /// [`forward_hidden`] with one rotary position per token, `[seq_len]`:
    /// the trunk [`forward_with_positions`] runs before its LM head, which is
    /// what cut cross-entropy needs from a packed batch.
    ///
    /// `None` is [`forward_hidden`]. With positions, the architectures are
    /// those of [`supports_packed_positions`], and any other errors as
    /// [`forward_with_positions`] does.
    ///
    /// [`forward_hidden`]: Self::forward_hidden
    /// [`forward_with_positions`]: Self::forward_with_positions
    /// [`supports_packed_positions`]: Self::supports_packed_positions
    pub fn forward_hidden_with_positions(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let Some(p) = positions else {
            return self.forward_hidden(input_ids, mask);
        };
        let p = Some(p);
        dispatch_groups!(self;
            [
                Llama, Qwen2, Qwen3, Qwen3MoE, Qwen3Next, Gemma, Gemma4,
                Mistral, Phi, Phi4, DeepSeek, Cohere, Granite, GptOss,
                MuseGlimmer, Nanbeige, Lfm3, MiniCpm5MoE, Lfm2, Lfm2Moe, Flint, MiniMaxM3, Step5
            ] => |m| m.model.forward_with_positions(input_ids, mask, p);
            Self::Mixtral(m) => m.model.forward_with_capture(input_ids, mask, None, p, None),
            Self::Olmoe(m) => m.model.forward_with_capture(input_ids, mask, None, p, None),
            Self::Glm4Moe(m) => m.model.forward_with_capture(input_ids, mask, None, p, None),
            Self::Llama4(m) => m.model.forward(input_ids, mask, p),
            Self::NemotronH(m) => m.backbone.forward_with_positions(input_ids, mask, p),
            Self::Mllama(m) => m
                .language_model
                .forward_with_positions(input_ids, None, mask, p),
            other => Err(Exception::custom(format!(
                "forward_hidden_with_positions is not implemented for {other:?}; \
                 check supports_packed_positions() before calling"
            ))),
        )
    }

    /// [`forward_with_cache`](Self::forward_with_cache) returning the last
    /// position's logits, `[B, 1, vocab]`, for a caller that samples from them
    /// alone: a prefill, or a decode step.
    ///
    /// The LM head runs on that one position, so a long prompt never
    /// materialises the `[B, T, vocab]` logits. The cache is filled as the full
    /// forward fills it. The hybrid architectures answer through
    /// [`forward_with_hybrid_cache_last`](Self::forward_with_hybrid_cache_last),
    /// and the encoder, diffusion and image architectures have no cached
    /// decode, so they take the error [`forward_with_cache`](Self::forward_with_cache)
    /// gives (BERT's last hidden state, which is not logits).
    pub fn forward_with_cache_last(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        dispatch_groups!(self;
            [
                Llama, Llama4, Qwen2, Qwen3, Qwen3MoE, Mixtral, Olmoe, Glm4Moe, Gemma, Mistral, Phi, Phi4,
                DeepSeek, Cohere, Granite, GptOss, Gemma4, Mllama, MuseGlimmer, Nanbeige, MiniCpm5MoE, Flint, MiniMaxM3, Step5
            ] => |m| m.forward_with_cache_last(input_ids, mask, cache);
            Self::DeepSeekV4(m) => Ok(last_token_hidden(&m.forward_with_caches(input_ids, mask, cache)?)),
            Self::Mistral4(m) => Ok(last_token_hidden(&m.forward_with_cache(input_ids, mask, cache)?)),
            Self::NemotronH(_)
            | Self::Qwen3Next(_)
            | Self::Qwen4Exp(_)
            | Self::Inkling2(_)
            | Self::Lfm3(_)
            | Self::Lfm2(_) | Self::Lfm2Moe(_)
            | Self::KimiLinear(_)
            | Self::Bert(_)
            | Self::DiffusionGemma(_) => Ok(last_token_hidden(
                &self.forward_with_cache(input_ids, mask, cache)?,
            )),
        )
    }

    pub fn forward_with_cache(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        dispatch_groups!(self;
            [
                Llama, Llama4, Qwen2, Qwen3, Qwen3MoE, Mixtral, Olmoe, Glm4Moe, Gemma, Mistral, Phi, Phi4,
                DeepSeek, Cohere, Granite, GptOss, Gemma4, Mllama, MuseGlimmer, Nanbeige, MiniCpm5MoE, Flint, MiniMaxM3, Step5, Mistral4
            ] => |m| m.forward_with_cache(input_ids, mask, cache);
            Self::DeepSeekV4(m) => m.forward_with_caches(input_ids, mask, cache),
            // Hybrid recurrent+attention models require both a KV cache and a
            // Mamba/GDN state cache. Use `forward_with_hybrid_cache` instead.
            Self::NemotronH(_)
            | Self::Qwen3Next(_)
            | Self::Qwen4Exp(_)
            | Self::Inkling2(_)
            | Self::Lfm3(_)
            | Self::Lfm2(_) | Self::Lfm2Moe(_)
            | Self::KimiLinear(_) => {
                Err(Exception::custom(
                    "Hybrid architecture requires both KV and Mamba caches. \
                     Use DynamicModel::forward_with_hybrid_cache with both \
                     create_cache() and create_mamba_cache().",
                ))
            }
            // BERT is encoder-only (no autoregressive cache) — delegate to standard forward.
            Self::Bert(m) => EncoderModel::forward(m, input_ids, mask),
            // DiffusionGemma's KV cache is internal to its encoder–decoder
            // generate loop and is not a standard causal KV cache.
            Self::DiffusionGemma(_) => Err(Exception::custom(
                "DiffusionGemma does not support forward_with_cache. Use \
                 DynamicModel::as_diffusion_gemma_mut().generate(...).",
            )),
        )
    }

    /// A KV cache for `max_seq_len` tokens, holding keys and values in the
    /// model's [`compute_dtype`](Self::compute_dtype).
    ///
    /// The layout (layers, heads, head size) is the architecture's own. The
    /// dtype used to be `KVCacheConfig`'s default of f32 whatever the model ran
    /// in, which doubled every memory estimate made from the cache's config and
    /// allocated a fused batch cache twice the size of the one the model fills.
    pub fn create_cache(&self, max_seq_len: usize) -> KVCache {
        let layout = self.create_cache_layout(max_seq_len);
        let config = layout.config().clone().with_dtype(self.compute_dtype());
        KVCache::new(config)
    }

    /// Cache layout for sequential generation, including a linear speculative
    /// verification pass. Each update retains the preceding window minus one
    /// key, so the entire most recent append can be rewound. Use create_cache
    /// for arbitrary historical edits, tree masks or full-prefix sharing.
    pub fn decode_cache_config(&self, max_seq_len: usize) -> KVCacheConfig {
        if let Self::MuseGlimmer(model) = self {
            return model.decode_cache_config(max_seq_len);
        }
        let base = self
            .create_cache_layout(max_seq_len)
            .config()
            .clone()
            .with_dtype(self.compute_dtype());
        match self {
            Self::GptOss(model) if model.config().sliding_window > 0 => {
                let c = model.config();
                base.with_layer_windows(|i| {
                    (c.attention_type_at(i)
                        == crate::architectures::gpt_oss::AttentionType::SlidingAttention)
                        .then_some(c.sliding_window as usize)
                })
            }
            Self::Gemma4(model) if model.config.sliding_window > 0 => {
                let c = &model.config;
                base.with_layer_shapes(|i| {
                    let dim = c.layer_head_dim(i) as usize;
                    let heads = if c.kv_shared_source_layer(i).is_some() {
                        0
                    } else {
                        c.layer_num_kv_heads(i) as usize
                    };
                    (heads, dim, dim)
                })
                .with_layer_windows(|i| {
                    (!c.is_full_attention(i)).then_some(c.sliding_window as usize)
                })
            }
            _ => base,
        }
    }

    /// Build a sequential cache with the requested storage precision.
    pub fn create_decode_cache_with_mode(&self, max_seq_len: usize, mode: CacheMode) -> KVCache {
        Self::cache_from_config(self.decode_cache_config(max_seq_len), mode)
    }

    fn create_cache_layout(&self, max_seq_len: usize) -> KVCache {
        dispatch_groups!(self;
            [Llama, Gemma, Mistral, Phi, Phi4, DeepSeek, Granite, Qwen4Exp, Inkling2, MuseGlimmer, Nanbeige, Lfm3, MiniCpm5MoE, Lfm2, Lfm2Moe, Flint, MiniMaxM3, Step5, Qwen3Next, DeepSeekV4, Mistral4]
                => |m| m.create_cache(max_seq_len),
            [Qwen2, Qwen3, NemotronH] => |m| KVCache::new(KVCacheConfig::new(
                m.config().num_hidden_layers() as usize,
                max_seq_len,
                m.config().num_kv_heads() as usize,
                m.config().head_dim() as usize,
            )),
            [Llama4, Gemma4] => |m| KVCache::new(KVCacheConfig::new(
                m.config.num_hidden_layers as usize,
                max_seq_len,
                m.config.num_key_value_heads as usize,
                m.config.head_dim as usize,
            ));
            Self::Qwen3MoE(m) => KVCache::new(KVCacheConfig::new(
                m.config.num_hidden_layers as usize,
                max_seq_len,
                m.config.num_kv_heads() as usize,
                m.config.head_dim as usize,
            )),
            Self::Mixtral(m) => KVCache::new(KVCacheConfig::new(
                m.config.num_hidden_layers as usize,
                max_seq_len,
                m.config.num_kv_heads() as usize,
                m.config.head_dim() as usize,
            )),
            Self::Olmoe(m) => KVCache::new(KVCacheConfig::new(
                m.config.num_hidden_layers as usize,
                max_seq_len,
                m.config.num_kv_heads() as usize,
                m.config.head_dim() as usize,
            )),
            Self::Glm4Moe(m) => KVCache::new(KVCacheConfig::new(
                m.config.num_hidden_layers as usize,
                max_seq_len,
                m.config.num_kv_heads() as usize,
                m.config.head_dim() as usize,
            )),
            Self::Cohere(m) => KVCache::new(KVCacheConfig::new(
                m.config.num_hidden_layers as usize,
                max_seq_len,
                m.config.num_key_value_heads as usize,
                m.config.head_dim() as usize,
            )),
            Self::GptOss(m) => KVCache::new(KVCacheConfig::new(
                m.config().num_hidden_layers as usize,
                max_seq_len,
                m.config().num_key_value_heads as usize,
                m.config().head_dim as usize,
            )),
            Self::Bert(_) | Self::DiffusionGemma(_) => {
                KVCache::new(KVCacheConfig::new(0, 0, 0, 0))
            }
            // Sized for the text decoder; cross-attention layers hold unused slots
            // so slot indices stay equal to layer indices.
            Self::Mllama(m) => {
                let tc = &m.config.text_config.llama;
                KVCache::new(KVCacheConfig::new(
                    tc.num_hidden_layers as usize,
                    max_seq_len,
                    tc.num_kv_heads() as usize,
                    tc.get_head_dim() as usize,
                ))
            }
            Self::KimiLinear(m) => m.create_cache(max_seq_len).kv,
        )
    }

    /// Create a KV cache with a specific cache mode (e.g., quantized).
    ///
    /// This builds the same cache configuration as `create_cache` but applies
    /// the specified mode. Use `CacheMode::Quantized { bits: 8, group_size: 64 }`
    /// for the recommended q8_0 "free lunch" (< 0.4% PPL loss, 12-38% throughput gain).
    pub fn create_cache_with_mode(&self, max_seq_len: usize, mode: CacheMode) -> KVCache {
        Self::cache_from_config(self.create_cache(max_seq_len).config().clone(), mode)
    }

    /// Apply a storage policy to a previously sized model layout.
    pub fn cache_from_config(base_config: KVCacheConfig, mode: CacheMode) -> KVCache {
        let safe_mode = sanitize_cache_mode_for_config(&base_config, mode);
        if safe_mode != mode {
            tracing::info!(
                requested = %mode.describe(),
                normalized = %safe_mode.describe(),
                key_head_dim = base_config.head_dim,
                value_head_dim = base_config.value_head_dim,
                "KV cache: normalized requested cache mode"
            );
        }

        let config = base_config.with_mode(safe_mode);
        KVCache::new(config)
    }

    pub fn create_mamba_cache(&self) -> Option<MambaCache> {
        match self {
            Self::NemotronH(m) => Some(MambaCache::new(m.config().num_hidden_layers() as usize)),
            Self::Qwen3Next(m) => Some(m.create_mamba_cache()),
            // GDN state plus the indexer and PLE states; see `Qwen4ExpCacheLayout`.
            Self::Qwen4Exp(m) => Some(m.create_mamba_cache()),
            // 4 short-conv slots per logical layer execution (kv + post_attn + post_mlp).
            Self::Inkling2(m) => Some(m.create_mamba_cache()),
            Self::Lfm3(m) => Some(m.create_mamba_cache()),
            Self::Lfm2(m) | Self::Lfm2Moe(m) => Some(m.create_mamba_cache()),
            Self::MiniMaxM3(m) => m.create_mamba_cache(),
            Self::KimiLinear(m) => Some(MambaCache::new(m.model.config.num_hidden_layers as usize)),
            // Only a Granite with Mamba layers; plain and MoE Granite are
            // attention-only.
            Self::Granite(m) => m.create_mamba_cache(),
            _ => None,
        }
    }

    pub fn forward_with_hybrid_cache(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
    ) -> Result<Array, Exception> {
        match self {
            Self::NemotronH(m) => m.forward_with_cache(input_ids, mask, kv_cache, mamba_cache),
            Self::Qwen3Next(m) => m.forward_with_cache(input_ids, mask, kv_cache, mamba_cache),
            Self::Qwen4Exp(m) => m.forward_with_cache(input_ids, mask, kv_cache, mamba_cache),
            Self::Inkling2(m) => m.forward_with_cache(input_ids, mask, kv_cache, mamba_cache),
            Self::Lfm3(m) => m.forward_with_cache(input_ids, mask, kv_cache, mamba_cache),
            Self::Lfm2(m) | Self::Lfm2Moe(m) => {
                m.forward_with_cache(input_ids, mask, kv_cache, mamba_cache)
            }
            Self::MiniMaxM3(m) => {
                m.forward_with_hybrid_cache(input_ids, mask, kv_cache, mamba_cache)
            }
            Self::KimiLinear(m) => {
                m.forward_with_split_caches(input_ids, mask, kv_cache, mamba_cache, None)
            }
            Self::Granite(m) => m.forward_with_hybrid_cache(input_ids, mask, kv_cache, mamba_cache),
            _ => self.forward_with_cache(input_ids, mask, kv_cache),
        }
    }

    /// [`forward_with_hybrid_cache`](Self::forward_with_hybrid_cache) returning
    /// the last position's logits, `[B, 1, vocab]`, for a caller that samples
    /// from them alone: a prefill, or a decode step. Every causal architecture
    /// runs its head on that one position: the hybrids (Qwen 3.5, Qwen4-Exp,
    /// Nemotron-H, and Granite with Mamba layers) here, the rest through
    /// [`forward_with_cache_last`](Self::forward_with_cache_last).
    pub fn forward_with_hybrid_cache_last(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
    ) -> Result<Array, Exception> {
        match self {
            Self::Qwen3Next(m) => m.forward_with_cache_last(input_ids, mask, kv_cache, mamba_cache),
            Self::Granite(m) => {
                m.forward_with_hybrid_cache_last(input_ids, mask, kv_cache, mamba_cache)
            }
            Self::NemotronH(m) => m.forward_with_cache_last(input_ids, mask, kv_cache, mamba_cache),
            Self::Qwen4Exp(m) => m.forward_with_cache_last(input_ids, mask, kv_cache, mamba_cache),
            Self::Inkling2(m) => m.forward_with_cache_last(input_ids, mask, kv_cache, mamba_cache),
            Self::Lfm3(m) => m.forward_with_cache_last(input_ids, mask, kv_cache, mamba_cache),
            Self::Lfm2(m) | Self::Lfm2Moe(m) => {
                m.forward_with_cache_last(input_ids, mask, kv_cache, mamba_cache)
            }
            Self::MiniMaxM3(m) => {
                m.forward_with_hybrid_cache_last(input_ids, mask, kv_cache, mamba_cache)
            }
            Self::KimiLinear(m) => Ok(last_token_hidden(&m.forward_with_split_caches(
                input_ids,
                mask,
                kv_cache,
                mamba_cache,
                None,
            )?)),
            _ => self.forward_with_cache_last(input_ids, mask, kv_cache),
        }
    }

    /// Generate from `ids` with the model's own caches (the attention KV cache
    /// and, for a hybrid architecture, the recurrent state), as `pmetal infer`
    /// does: the pipelined decode loop, calling `on_token` with each token as
    /// it is read back. `on_token` returns `false` to stop.
    ///
    /// The one call every in-process caller that has a model in hand makes
    /// (the Python bindings, task evaluation), so the cache sizing and the
    /// hybrid wiring are written once.
    pub fn generate_streaming(
        &mut self,
        ids: &[u32],
        config: GenerationConfig,
        on_token: impl FnMut(u32) -> bool,
    ) -> Result<GenerationOutput, Exception> {
        let mut cache =
            KVCache::new(self.decode_cache_config(ids.len() + config.max_new_tokens + 64));
        let mut mamba = self.create_mamba_cache();
        crate::generation::generate_cached_async_streaming(
            |input, cache| {
                self.forward_with_hybrid_cache_last(input, None, Some(cache), mamba.as_mut())
            },
            ids,
            config,
            &mut cache,
            on_token,
        )
    }

    ///
    /// # Arguments
    /// * `input_ids` — `[N_active, 1]` int32 token ids, one per active slot.
    /// * `active_indices` — batch rows in the fused cache corresponding to
    ///   each row of `input_ids`, in the same order.
    /// * `cache` — fused per-layer KV store shared across all slots.
    ///
    /// Returns logits of shape `[N_active, 1, vocab_size]`.
    ///
    /// Architectures that opt in must override via a dedicated match arm
    /// populated by the Tier-1 / Tier-2 rollouts. The default path returns
    /// a typed error so callers gate on [`Self::supports_fused_batched`].
    pub fn forward_batched(
        &mut self,
        input_ids: &Array,
        active_indices: &[usize],
        cache: &mut FusedBatchKVCache,
    ) -> Result<Array, Exception> {
        dispatch_groups!(self;
            // GPT-OSS intentionally omitted — `supports_fused_batched` returns false.
            [Llama, Mistral, Qwen2, Qwen3, Qwen3MoE, Gemma, Phi, Phi4, Cohere, Granite]
                => |m| m.forward_batched_impl(input_ids, active_indices, cache);
            other => Err(Exception::custom(format!(
                "forward_batched not implemented for {:?} — check supports_fused_batched first",
                other.architecture()
            ))),
        )
    }
}
