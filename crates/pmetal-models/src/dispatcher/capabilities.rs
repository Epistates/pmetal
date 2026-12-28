//! Architecture capabilities, introspection, LM head extraction, and MoE offload controls.

use std::path::Path;
use std::sync::Arc;

use crate::architectures::*;
use crate::traits::ModelConfig;
use pmetal_runtime::compat::{Array, Dtype, Exception, ModuleParametersExt, nn, ops};
use pmetal_runtime::distributed::Group;

use super::{DynamicModel, LmHead};

impl DynamicModel {
    /// Whether [`forward_with_cross_states`] conditions on vision features for
    /// this architecture.
    ///
    /// [`forward_with_cross_states`]: Self::forward_with_cross_states
    pub fn supports_cross_attention(&self) -> bool {
        matches!(self, Self::Mllama(_))
    }

    /// Shard supported architectures (`Llama`, `Qwen3`, dense `Gemma4`) across
    /// Megatron-style tensor-parallel `group`.
    ///
    /// Returns `Ok(true)` when the model was sharded, `Ok(false)` when this
    /// architecture has no TP sharding pass yet, or `Err` on invalid head/dim
    /// divisibility or unsupported MoE layers.
    pub fn shard_for_tensor_parallel(&mut self, group: Arc<Group>) -> Result<bool, Exception> {
        match self {
            Self::Llama(m) => {
                m.shard_for_tensor_parallel(group)?;
                Ok(true)
            }
            Self::Qwen3(m) => {
                m.shard_for_tensor_parallel(group)?;
                Ok(true)
            }
            Self::Gemma4(m) => {
                m.shard_for_tensor_parallel(group)?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// Whether [`forward_with_positions`] actually applies the positions for
    /// this architecture, rather than accepting and dropping them.
    ///
    /// [`forward_with_positions`]: Self::forward_with_positions
    pub fn supports_packed_positions(&self) -> bool {
        // A Granite hybrid's attention layers carry no positions (NoPE); its
        // Mamba layers read them to reset where a packed sequence restarts.
        if let Self::Granite(m) = self {
            return m.config.uses_rope() || m.config.has_mamba_layers();
        }
        if let Self::MiniMaxM3(m) = self {
            return !m.config().has_lightning_layers();
        }
        matches!(
            self,
            Self::Llama(_)
                | Self::Llama4(_)
                | Self::Qwen2(_)
                | Self::Qwen3(_)
                | Self::Qwen3MoE(_)
                | Self::Mixtral(_)
                | Self::Olmoe(_)
                | Self::Glm4Moe(_)
                | Self::Qwen3Next(_)
                | Self::Gemma(_)
                | Self::Gemma4(_)
                | Self::Mistral(_)
                | Self::Phi(_)
                | Self::Phi4(_)
                | Self::DeepSeek(_)
                | Self::Cohere(_)
                | Self::GptOss(_)
                | Self::Mllama(_)
                | Self::MuseGlimmer(_) | Self::Nanbeige(_)
                | Self::MiniCpm5MoE(_)
                | Self::Flint(_)
                | Self::Step5(_)
                // Its Mamba layers reset where the positions restart.
                | Self::NemotronH(_)
        )
    }

    /// Whether this is an encoder-only model, whose `mask` argument is a
    /// `[batch, seq]` padding mask (non-zero for real tokens) rather than the
    /// additive attention mask the causal models take.
    ///
    /// A bidirectional encoder attends over the whole row, so a batch padded to
    /// its longest member embeds each row differently from the same row alone
    /// unless the padding is hidden; a causal model's right-padding is already
    /// out of reach of the real tokens and needs no mask.
    pub fn takes_padding_mask(&self) -> bool {
        matches!(self, Self::Bert(_))
    }

    /// Whether some layer carries recurrent state that two sequences packed
    /// into one row would share. The block-diagonal mask of a packed batch
    /// only reaches attention; a recurrent layer has to reset at the
    /// boundary itself. The Mamba-2 layers of Nemotron-H and Granite do (they
    /// read the position ids, see [`forward_with_positions`]); the gated delta
    /// net of Qwen 3.5 and Qwen4-Exp does not, and those models are trained on
    /// unpacked batches.
    ///
    /// [`forward_with_positions`]: Self::forward_with_positions
    pub fn has_unresettable_recurrent_layers(&self) -> bool {
        self.create_mamba_cache().is_some()
            && !matches!(self, Self::NemotronH(_) | Self::Granite(_))
    }

    /// Recompute each decoder layer's activations during the backward pass
    /// instead of holding them for it.
    ///
    /// Peak activation memory stops scaling with depth, at the cost of one
    /// extra forward per step. Training only: the flag is ignored on any
    /// forward that carries a KV cache, since generation has no backward pass
    /// for the recompute to pay for.
    ///
    /// Returns `false` when this architecture's trunk does not implement it, so
    /// a caller can report that honestly rather than assume it took effect.
    pub fn set_gradient_checkpointing(&mut self, enabled: bool) -> bool {
        match self.grad_checkpoint_flag_mut() {
            Some(flag) => {
                *flag = enabled;
                true
            }
            None => false,
        }
    }

    /// Whether this architecture's trunk can checkpoint its layers.
    ///
    /// Callers have to ask before enabling, and enabling needs `&mut self`,
    /// which is why this is separate from [`set_gradient_checkpointing`].
    ///
    /// [`set_gradient_checkpointing`]: Self::set_gradient_checkpointing
    pub fn supports_gradient_checkpointing(&self) -> bool {
        self.grad_checkpoint_flag().is_some()
    }

    /// Whether checkpointing is currently on.
    pub fn is_gradient_checkpointing(&self) -> bool {
        self.grad_checkpoint_flag() == Some(true)
    }

    /// The trunk's checkpointing flag, for architectures that have one.
    ///
    /// Both this and its shared-reference twin expand from
    /// `dispatch_grad_checkpoint_models!`, so `supports_gradient_checkpointing`
    /// and `set_gradient_checkpointing` cannot drift.
    fn grad_checkpoint_flag_mut(&mut self) -> Option<&mut bool> {
        dispatch_grad_checkpoint_models!(mut self)
    }

    fn grad_checkpoint_flag(&self) -> Option<bool> {
        dispatch_grad_checkpoint_models!(ref self)
    }

    /// The token-embedding layer, for architectures that have a single one.
    ///
    /// The input embedding is where NEFTune noise goes, and where a caller that
    /// wants to run the trunk on embeddings it built itself (multimodal, soft
    /// prompts) has to reach. Excludes Flux, which has no token embedding.
    pub fn token_embedding_mut(&mut self) -> Option<&mut nn::Embedding> {
        dispatch_groups!(self;
            [
                Llama, Llama4, Qwen2, Qwen3, Qwen3MoE, Mixtral, Olmoe, Glm4Moe, Qwen3Next, Qwen4Exp, Gemma,
                Gemma4, Mistral, Phi, Phi4, DeepSeek, Cohere, Granite, GptOss, Inkling2,
                MuseGlimmer, Nanbeige, Lfm3, MiniCpm5MoE, Lfm2, Lfm2Moe, Flint, MiniMaxM3, Step5
            ] => |m| Some(&mut m.model.embed_tokens);
            Self::NemotronH(m) => Some(&mut m.backbone.embeddings),
            Self::Mllama(m) => Some(&mut m.language_model.embed_tokens),
            Self::Bert(_) | Self::DiffusionGemma(_) => None,
        )
    }

    /// The untied LM head, when this architecture has one.
    fn lm_head_layer(&self) -> Option<&nn::Linear> {
        dispatch_groups!(self;
            [
                Llama, Llama4, Qwen2, Qwen3, Qwen3MoE, Mixtral, Olmoe, Glm4Moe, Qwen3Next, Qwen4Exp,
                Mistral, Phi, Phi4, DeepSeek, Cohere, Granite, GptOss, NemotronH,
                MuseGlimmer, Nanbeige, Lfm3, MiniCpm5MoE, Lfm2, Lfm2Moe, Flint, MiniMaxM3, Step5
            ] => |m| m.lm_head.as_ref();
            Self::Mllama(m) => Some(&m.lm_head),
            Self::Inkling2(m) => Some(&m.lm_head),
            Self::Gemma(_)
            | Self::Gemma4(_)
            | Self::Bert(_)
            | Self::DiffusionGemma(_) => None,
        )
    }

    /// Where the projection onto the vocabulary sits in the walk
    /// [`VisitLinears`](pmetal_runtime::compat::VisitLinears) makes, when it is
    /// a layer of its own; `None` when the model ties it to the token
    /// embedding or has none.
    ///
    /// Found by identity rather than by name, so it holds whatever the layer
    /// is called. This is the layer an empty LoRA `target_modules` leaves
    /// out, as the model's output embedding is in PEFT's `all-linear`.
    pub fn output_projection_path(&mut self) -> Option<String> {
        let head: *const nn::Linear = self.lm_head_layer()?;
        let mut found = None;
        pmetal_runtime::compat::VisitLinears::visit_linears_mut(self, "", &mut |path, linear| {
            if std::ptr::eq(linear, head) {
                found = Some(path.to_string());
            }
        });
        found
    }

    /// The LM head as cut cross-entropy computes the loss from it: the
    /// logits of `hidden`, what [`forward_hidden`](Self::forward_hidden)
    /// returns, are `softcap(logit_scale · (hidden·Wᵀ + b))`.
    ///
    /// The weight is the one [`Linear::forward`](nn::Linear::forward) would
    /// multiply by, adapter folded in, so a loss built on it trains an adapter
    /// on the head as the forward pass would; take it inside the function
    /// being differentiated, where the adapter's parameters are the traced
    /// ones. A model that ties its embeddings uses the embedding matrix.
    ///
    /// `None` when the logits are not of that form, or when no single weight
    /// reproduces the head (an adapter on it applying dropout).
    pub fn lm_head(&self) -> Option<LmHead> {
        let (logit_scale, softcap) = match self {
            // `logits * logit_scale`.
            Self::Cohere(m) => (m.config.logit_scale, None),
            // `logits / logits_scaling`.
            Self::Granite(m) => (m.config.logits_scaling.recip(), None),
            // `cap · tanh(logits / cap)`.
            Self::Gemma(m) => (1.0, m.model.config.final_logit_softcapping),
            Self::Gemma4(m) => (1.0, m.config.final_logit_softcapping),
            Self::Inkling2(m) => (1.0, Some(m.config.final_logit_softcapping)),
            // `softcap(logits * output_multiplier, final_logit_softcapping)`.
            Self::MuseGlimmer(m) => (
                m.model.config.output_multiplier,
                Some(m.model.config.final_logit_softcapping),
            ),
            Self::Bert(_) | Self::DiffusionGemma(_) => return None,
            _ => (1.0, None),
        };
        let (weight, bias) = match self.lm_head_layer() {
            Some(linear) => (linear.effective_weight()?, linear.bias.value.clone()),
            None => {
                let params = self.flatten_params();
                let tied = params
                    .get("model.embed_tokens.weight")
                    .or_else(|| params.get("backbone.embeddings.weight"))?;
                let tied = if tied.dtype() == Dtype::Uint8 {
                    ops::from_fp8(tied, Dtype::Bfloat16).ok()?
                } else {
                    tied.clone()
                };
                (tied, None)
            }
        };
        Some(LmHead {
            weight,
            bias,
            logit_scale,
            softcap: softcap.filter(|cap| *cap != 0.0),
        })
    }

    /// The matrix that projects hidden states onto the vocabulary,
    /// `[vocab, hidden]` and dense. See [`lm_head`](Self::lm_head).
    pub fn lm_head_weight(&self) -> Option<Array> {
        self.lm_head().map(|head| head.weight)
    }

    /// Set the NEFTune noise scale on the token embedding, or clear it.
    ///
    /// NEFTune (Jain et al., 2023) perturbs the embedding output during
    /// training. `alpha` is typically 5 to 15; `None` turns it off.
    ///
    /// Returns `false` when this architecture has no single token embedding to
    /// put it on, so a caller can say so rather than assume it took.
    pub fn set_neftune_alpha(&mut self, alpha: Option<f32>) -> bool {
        match self.token_embedding_mut() {
            Some(embedding) => {
                embedding.neftune_alpha = alpha;
                true
            }
            None => false,
        }
    }

    /// The dtype the model computes in: that of its floating-point parameters.
    ///
    /// Read from a one-dimensional parameter (a norm weight, which no quantizer
    /// touches), falling back to any floating-point one, never from a packed
    /// weight: a `uint32` payload read as the model dtype is silent noise.
    /// `Float32` for a model with no floating-point parameter at all.
    pub fn compute_dtype(&self) -> Dtype {
        if let Self::MuseGlimmer(m) = self {
            return m.activation_dtype();
        }
        let params = self.flatten_params();
        params
            .iter()
            .filter(|(_, array)| {
                matches!(
                    array.dtype(),
                    Dtype::Float16 | Dtype::Bfloat16 | Dtype::Float32
                )
            })
            .min_by_key(|(name, array)| (array.ndim() != 1, name.to_string()))
            .map_or(Dtype::Float32, |(_, array)| array.dtype())
    }

    /// Whether this architecture has a fused `[N, 1]` batched-decode
    /// implementation. Continuous batching falls back to the per-slot
    /// serial path when this is `false`. Hybrid attn+recurrent archs
    /// (Mamba/GDN) and bespoke attention variants (MLA, MoD) stay on
    /// the fallback until dedicated fused designs land.
    ///
    /// Per-arch gates reject configs the fused path can't currently
    /// handle (sliding-window attention, softcapping variants that
    /// haven't been plumbed through, etc.). When adding a new arch,
    /// default to `false` and expose `true` only after a parity test.
    pub fn supports_fused_batched(&self) -> bool {
        if self.layer_stream_stats().is_some() {
            return false;
        }
        match self {
            // Every arch below gates on `has_scalar_rope`: `BatchedGqaAttnCfg`
            // is scalar-only by design, carrying one `rope_base` and position
            // scale, so a scaled RoPE (Llama 3 bands, YaRN, LongRoPE, dynamic
            // NTK) takes the serial fallback. The fused path would rotate it
            // as plain RoPE and disagree with the model's own serial decode;
            // `BatchedGqaAttnCfg::for_rotary` refuses if one slips through.
            Self::Llama(m) => m.has_scalar_rope(),
            Self::Mistral(m) => m.config().sliding_window.is_none() && m.has_scalar_rope(),
            Self::Qwen2(m) => !m.config().use_sliding_window && m.has_scalar_rope(),
            Self::Qwen3(m) => !m.config.use_sliding_window && m.has_scalar_rope(),
            // Qwen3-MoE reuses the GQA attention block (with qk-norm); the
            // token-level MoE router already flattens `[N, 1, H]` cleanly
            // via `forward_stacked`.
            Self::Qwen3MoE(m) => m.has_scalar_rope(),
            // GPT-OSS: takes the serial decode path. Its attention has learned
            // per-head *sinks* (an extra softmax-denominator term) and YARN
            // per-dim RoPE frequencies, neither of which the shared scalar
            // `BatchedGqaAttnCfg` + `fused_sdpa` block can express. The serial
            // `GptOssAttention::forward` applies both correctly; enabling the
            // fused path would silently drop the sink term. Re-enable only
            // after threading sinks through `batched_gqa_attn`.
            Self::GptOss(_) => false,
            // Gemma1 uses `batched_prenorm_layer`. Gemma2 uses the 4-norm
            // peri-norm helper plus optional per-layer sliding window and
            // attention logit softcap.
            //
            // Gemma 3 takes the serial fallback. Two things the fused skeleton
            // cannot express: its QK-norm, which the `BatchedGqaAttnCfg` path
            // has no slot for between projection and RoPE, and its two RoPE
            // bases — the cfg carries one scalar `rope_base`, read from
            // `layers[0]`, which for Gemma 3 is a *sliding* layer, so every
            // global layer would get the local base. Correct and serial beats
            // fast and wrong.
            Self::Gemma(m) => !m.config().is_gemma3 && m.has_scalar_rope(),
            // Phi/Phi4: partial RoPE handled by `BatchedGqaAttnCfg::with_rope_dims`.
            // LongRoPE configs take the serial fallback like every scaled RoPE.
            // Sliding-window Phi configs likewise stay on serial until the
            // per-layer overlay is wired into the arch loop.
            Self::Phi(m) | Self::Phi4(m) => {
                m.config().sliding_window.is_none() && m.has_scalar_rope()
            }
            // Cohere: parallel decoder block via `batched_parallel_block`.
            // Sliding-window-with-non-global-layers configs need a per-layer
            // sliding overlay; defer those to a follow-up.
            Self::Cohere(m) => {
                // The fused block is one global, rotated, un-normalized
                // attention shape: Cohere2 layers and Command R+'s query/key
                // norm take the serial path.
                !m.config.has_cohere2_layers() && !m.config.use_qk_norm && m.has_scalar_rope()
            }
            // Granite: plain `granite` configs route through
            // `batched_prenorm_layer`. The MoE and hybrid families (experts,
            // shared MLP, Mamba state) stay on serial.
            //
            // So do configs with a non-unit `residual_multiplier` — which is
            // every released Granite. `batched_prenorm_layer` adds both
            // residual branches unscaled and has no channel for the scale, so
            // taking the fused path would silently drop it. Lifting this means
            // threading the multiplier into that helper.
            Self::Granite(m) => m.supports_fused_batched(),
            _ => false,
        }
    }

    /// Access the underlying Qwen2ForCausalLM if this is a Qwen2 / Qwen2.5-VL model.
    pub fn as_qwen2_mut(&mut self) -> Option<&mut Qwen2ForCausalLM> {
        match self {
            Self::Qwen2(m) => Some(m),
            _ => None,
        }
    }

    /// Access the underlying Qwen3ForCausalLM if this is a Qwen3 / Qwen3-VL model.
    pub fn as_qwen3_mut(&mut self) -> Option<&mut Qwen3ForCausalLM> {
        match self {
            Self::Qwen3(m) => Some(m),
            _ => None,
        }
    }

    /// Access the underlying Qwen3MoE if this is a Qwen3-MoE / Qwen3-VL-MoE model.
    pub fn as_qwen3_moe_mut(&mut self) -> Option<&mut Qwen3MoE> {
        match self {
            Self::Qwen3MoE(m) => Some(m),
            _ => None,
        }
    }

    /// Access the underlying Qwen3NextForCausalLM if this is a Qwen3.5 model.
    pub fn as_qwen3_next_mut(&mut self) -> Option<&mut Qwen3NextForCausalLM> {
        match self {
            Self::Qwen3Next(m) => Some(m),
            _ => None,
        }
    }

    /// Access the underlying Qwen4ExpForCausalLM if this is a Qwen4 / Qwen4-Exp model.
    pub fn as_qwen4_exp_mut(&mut self) -> Option<&mut Qwen4ExpForCausalLM> {
        match self {
            Self::Qwen4Exp(m) => Some(m),
            _ => None,
        }
    }

    /// Override active MoE experts per token and/or enable Eq. 4 per-token α
    /// norm rescaling ("Watch Your Norms") on supported MoE models.
    pub fn set_moe_routing_override(
        &mut self,
        override_cfg: crate::moe_routing::MoeRoutingOverride,
    ) -> Result<(), Exception> {
        if !override_cfg.is_active() {
            return Ok(());
        }
        match self {
            Self::Qwen4Exp(m) => m.set_moe_routing_override(override_cfg),
            Self::Qwen3Next(m) => m.set_moe_routing_override(override_cfg),
            Self::Qwen3MoE(m) => m.set_moe_routing_override(override_cfg),
            Self::Mixtral(m) => m.set_moe_routing_override(override_cfg),
            Self::Olmoe(m) => m.set_moe_routing_override(override_cfg),
            Self::Glm4Moe(m) => m.set_moe_routing_override(override_cfg),
            Self::Lfm2Moe(m) => m.set_moe_routing_override(override_cfg),
            Self::Flint(m) => m.set_moe_routing_override(override_cfg),
            Self::MiniMaxM3(m) => m.set_moe_routing_override(override_cfg),
            Self::Step5(m) => m.set_moe_routing_override(override_cfg),
            other => Err(Exception::custom(format!(
                "MoE routing override (--moe-top-k / --moe-norm-rescale) is not supported for architecture {:?}",
                other.architecture()
            ))),
        }
    }

    /// Configure recurrent / looped-depth execution over a middle block of layers
    /// (currently supported on Qwen4-Exp / Qwen4-MoE).
    pub fn set_looped_depth(
        &mut self,
        config: crate::looped_depth::LoopedDepthConfig,
    ) -> Result<(), Exception> {
        match self {
            Self::Qwen4Exp(m) => m.set_looped_depth(config),
            other => Err(Exception::custom(format!(
                "Looped-depth execution (--loop-layers) is not supported for architecture {:?}",
                other.architecture()
            ))),
        }
    }

    /// Access the underlying Gemma4ForCausalLM if this is a Gemma 4 model.
    pub fn as_gemma4_mut(&mut self) -> Option<&mut Gemma4ForCausalLM> {
        match self {
            Self::Gemma4(m) => Some(m),
            _ => None,
        }
    }

    /// Access the underlying Inkling2ForCausalLM if this is an Inkling 2 model.
    pub fn as_inkling2_mut(&mut self) -> Option<&mut Inkling2ForCausalLM> {
        match self {
            Self::Inkling2(m) => Some(m),
            _ => None,
        }
    }

    /// Access the underlying [`DiffusionGemmaForBlockDiffusion`] for
    /// block-autoregressive discrete-diffusion generation (`generate(...)`),
    /// which is not expressible through the standard causal `forward` path.
    pub fn as_diffusion_gemma_mut(&mut self) -> Option<&mut DiffusionGemmaForBlockDiffusion> {
        match self {
            Self::DiffusionGemma(m) => Some(m),
            _ => None,
        }
    }

    /// Access the underlying [`MllamaForConditionalGeneration`] for
    /// image-conditioned decoding, which needs `pixel_values` /
    /// `aspect_ratio_ids` / `aspect_ratio_mask` that the uniform `forward`
    /// signature cannot carry.
    pub fn as_mllama_mut(&mut self) -> Option<&mut MllamaForConditionalGeneration> {
        match self {
            Self::Mllama(m) => Some(m),
            _ => None,
        }
    }

    pub fn vocab_size(&self) -> i32 {
        dispatch_groups!(self;
            [Qwen2, Qwen3, Gemma, Mistral, Phi, Phi4, NemotronH, Qwen3Next, Inkling2, MuseGlimmer, Nanbeige, Lfm3, MiniCpm5MoE, Lfm2, Lfm2Moe, Flint, MiniMaxM3, Step5]
                => |m| m.config().vocab_size(),
            [Llama4, Qwen3MoE, Mixtral, Olmoe, Glm4Moe, DeepSeek, Cohere, Granite, Gemma4, Qwen4Exp]
                => |m| m.config.vocab_size;
            Self::Llama(m) => m.model.config.vocab_size,
            Self::GptOss(m) => m.config().vocab_size,
            Self::Bert(m) => m.vocab_size() as i32,
            Self::DiffusionGemma(m) => m.vocab_size,
            Self::Mllama(m) => m.config.text_config.llama.vocab_size,
        )
    }

    pub fn hidden_size(&self) -> i32 {
        dispatch_groups!(self;
            [Qwen2, Qwen3, Gemma, Mistral, Phi, Phi4, NemotronH, Qwen3Next, Inkling2, MuseGlimmer, Nanbeige, Lfm3, MiniCpm5MoE, Lfm2, Lfm2Moe, Flint, MiniMaxM3, Step5]
                => |m| m.config().hidden_size(),
            [Llama4, Qwen3MoE, Mixtral, Olmoe, Glm4Moe, DeepSeek, Cohere, Granite, Gemma4, Qwen4Exp]
                => |m| m.config.hidden_size;
            Self::Llama(m) => m.model.config.hidden_size,
            Self::GptOss(m) => m.config().hidden_size,
            Self::Bert(m) => m.hidden_size() as i32,
            Self::DiffusionGemma(m) => m.encoder.config.hidden_size,
            Self::Mllama(m) => m.config.text_config.llama.hidden_size,
        )
    }

    /// Enable SSD-offloaded MoE inference: each sparse layer reads the experts
    /// its tokens route to from `experts_dir`.
    ///
    /// Set [`DynamicModelLoadOptions::prefer_expert_offload`](crate::dispatcher::DynamicModelLoadOptions::prefer_expert_offload) at load time to
    /// avoid materializing routed weights. Pass the original local checkpoint
    /// for a supported safetensors layout, a streamable GGUF source, or the
    /// output directory from `pmetal pack-experts`. Support depends on both
    /// the architecture and the on-disk projection format.
    pub fn enable_expert_offloading(&mut self, experts_dir: &Path) -> Result<(), Exception> {
        self.as_moe_offloadable_mut()
            .ok_or_else(crate::common::moe_offload::unsupported_moe_offload_error)?
            .enable_expert_offloading(experts_dir)
    }

    /// Enable SSD-offloaded MoE inference with an explicit slab budget in bytes.
    pub fn enable_expert_offloading_with_slab_bytes(
        &mut self,
        experts_dir: &Path,
        slab_bytes: usize,
    ) -> Result<(), Exception> {
        self.as_moe_offloadable_mut()
            .ok_or_else(crate::common::moe_offload::unsupported_moe_offload_error)?
            .enable_expert_offloading_with_slab_bytes(experts_dir, slab_bytes)
    }

    /// Enable SSD-offloaded MoE inference with explicit slab and cache options.
    pub fn enable_expert_offloading_with_options(
        &mut self,
        experts_dir: &Path,
        options: crate::expert_offload::ExpertOffloadOptions,
    ) -> Result<(), Exception> {
        self.as_moe_offloadable_mut()
            .ok_or_else(crate::common::moe_offload::unsupported_moe_offload_error)?
            .enable_expert_offloading_with_options(experts_dir, options)
    }

    fn offloaded_experts(&self) -> Option<&Arc<crate::expert_offload::OffloadedExperts>> {
        self.as_moe_offloadable()
            .and_then(crate::common::MoeOffloadable::offloaded_experts)
    }

    /// What the offloaded experts' files have been asked for since the last
    /// [`reset_expert_read_stats`](Self::reset_expert_read_stats), if expert
    /// offloading is enabled.
    pub fn expert_read_stats(&self) -> Option<crate::expert_offload::ExpertReadStats> {
        self.offloaded_experts().map(|e| e.stats())
    }

    /// Zero the expert read counters (if expert offloading is enabled).
    pub fn reset_expert_read_stats(&self) {
        if let Some(experts) = self.offloaded_experts() {
            experts.reset_stats();
        }
    }

    pub fn requires_expert_offloading(&self) -> bool {
        self.as_moe_offloadable()
            .is_some_and(crate::common::MoeOffloadable::requires_expert_offloading)
    }
}
