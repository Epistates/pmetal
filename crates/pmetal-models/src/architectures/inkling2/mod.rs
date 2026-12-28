//! Thinking Machines Inkling 2 / Inkling 2 Loop causal LM + vision tower.
//!
//! Covers `inkling2`, `inkling2_text`, `inkling2_loop`, and `inkling2_loop_text`
//! checkpoints (for example `thinkingmachines/Inkling-2-Mini` and
//! `thinkingmachines/Inkling-2-Mini-Base`).

pub mod config;
pub mod layers;
pub mod loader;
pub mod vision;

use std::collections::HashMap;

pub use config::*;
pub use layers::{
    Inkling2Attention, Inkling2BlockAttentionResidual, Inkling2LayerMessageGates,
    Inkling2MessageAttentionResidual, Inkling2RmsNorm, Inkling2ShortConvolution,
    Inkling2SparseMoeBlock, build_position_ids, softcap,
};
pub use loader::{load_inkling2_weights, load_inkling2_weights_with_options};
use pmetal_cache::kv_cache::{KVCache, KVCacheConfig, MambaCache};
use pmetal_runtime::compat::ops::{concatenate_axis, slice_axis};
use pmetal_runtime::compat::{
    Array, Dtype, Exception, Module, ModuleParamMut, ModuleParamRef, ModuleParameters,
    ModuleParametersExt, NestedValue, VisitLinears, child_path, nn,
};
use pmetal_runtime::impl_module_params;
pub use vision::*;

use crate::traits::CausalLMModel;

/// Single physical decoder layer for Inkling 2 / Inkling 2 Loop.
#[derive(Debug, Clone)]
pub struct Inkling2DecoderLayer {
    /// Physical layer index `[0, num_hidden_layers)`.
    pub layer_idx: usize,
    /// Whether this layer uses sliding-window attention (`hybrid_sliding`).
    pub is_sliding: bool,
    /// Whether this layer starts a new attention-residual block.
    pub is_block_boundary: bool,
    /// Block attention residual preparing attention inputs (`None` at layer 0).
    pub attention_input: Option<Inkling2BlockAttentionResidual>,
    /// Block attention residual preparing MLP inputs.
    pub mlp_input: Inkling2BlockAttentionResidual,
    /// Primary / query input RMSNorm.
    pub q_input_layernorm: Inkling2RmsNorm,
    /// Key input RMSNorm (`Some` on full-attention layers, `None` on sliding layers).
    pub k_input_layernorm: Option<Inkling2RmsNorm>,
    /// Value input RMSNorm (`Some` on full-attention layers, `None` on sliding layers).
    pub v_input_layernorm: Option<Inkling2RmsNorm>,
    /// Hybrid sliding/full self-attention.
    pub self_attn: Inkling2Attention,
    /// Post-attention causal short convolution (`conv_idx = 2`).
    pub post_attention_convolution: Inkling2ShortConvolution,
    /// Post-attention / pre-MLP RMSNorm.
    pub post_attention_layernorm: Inkling2RmsNorm,
    /// Sparse top-k MoE FFN.
    pub mlp: Inkling2SparseMoeBlock,
    /// Post-MLP causal short convolution (`conv_idx = 3`).
    pub post_mlp_convolution: Inkling2ShortConvolution,
    /// Cross-pass loop message gates (`Some` when `layer_idx` is inside `[core_start, core_end)`).
    pub message_gates: Option<Inkling2LayerMessageGates>,
}

impl ModuleParameters for Inkling2DecoderLayer {
    fn num_parameters(&self) -> usize {
        self.attention_input
            .as_ref()
            .map_or(0, ModuleParameters::num_parameters)
            + self.mlp_input.num_parameters()
            + self.q_input_layernorm.num_parameters()
            + self
                .k_input_layernorm
                .as_ref()
                .map_or(0, ModuleParameters::num_parameters)
            + self
                .v_input_layernorm
                .as_ref()
                .map_or(0, ModuleParameters::num_parameters)
            + self.self_attn.num_parameters()
            + self.post_attention_convolution.num_parameters()
            + self.post_attention_layernorm.num_parameters()
            + self.mlp.num_parameters()
            + self.post_mlp_convolution.num_parameters()
            + self
                .message_gates
                .as_ref()
                .map_or(0, ModuleParameters::num_parameters)
    }

    fn parameters(&self) -> ModuleParamRef<'_> {
        let mut out = ModuleParamRef::new();
        if let Some(ai) = &self.attention_input {
            out.insert("attention_input".into(), NestedValue::Map(ai.parameters()));
        }
        out.insert(
            "mlp_input".into(),
            NestedValue::Map(self.mlp_input.parameters()),
        );
        out.insert(
            "q_input_layernorm".into(),
            NestedValue::Map(self.q_input_layernorm.parameters()),
        );
        if let Some(kn) = &self.k_input_layernorm {
            out.insert(
                "k_input_layernorm".into(),
                NestedValue::Map(kn.parameters()),
            );
        }
        if let Some(vn) = &self.v_input_layernorm {
            out.insert(
                "v_input_layernorm".into(),
                NestedValue::Map(vn.parameters()),
            );
        }
        out.insert(
            "self_attn".into(),
            NestedValue::Map(self.self_attn.parameters()),
        );
        out.insert(
            "post_attention_convolution".into(),
            NestedValue::Map(self.post_attention_convolution.parameters()),
        );
        out.insert(
            "post_attention_layernorm".into(),
            NestedValue::Map(self.post_attention_layernorm.parameters()),
        );
        out.insert("mlp".into(), NestedValue::Map(self.mlp.parameters()));
        out.insert(
            "post_mlp_convolution".into(),
            NestedValue::Map(self.post_mlp_convolution.parameters()),
        );
        if let Some(mg) = &self.message_gates {
            out.insert("message_gates".into(), NestedValue::Map(mg.parameters()));
        }
        out
    }

    fn trainable_parameters(&self) -> ModuleParamRef<'_> {
        let mut out = ModuleParamRef::new();
        if let Some(ai) = &self.attention_input {
            let m = ai.trainable_parameters();
            if !m.is_empty() {
                out.insert("attention_input".into(), NestedValue::Map(m));
            }
        }
        let m = self.mlp_input.trainable_parameters();
        if !m.is_empty() {
            out.insert("mlp_input".into(), NestedValue::Map(m));
        }
        let m = self.q_input_layernorm.trainable_parameters();
        if !m.is_empty() {
            out.insert("q_input_layernorm".into(), NestedValue::Map(m));
        }
        if let Some(kn) = &self.k_input_layernorm {
            let m = kn.trainable_parameters();
            if !m.is_empty() {
                out.insert("k_input_layernorm".into(), NestedValue::Map(m));
            }
        }
        if let Some(vn) = &self.v_input_layernorm {
            let m = vn.trainable_parameters();
            if !m.is_empty() {
                out.insert("v_input_layernorm".into(), NestedValue::Map(m));
            }
        }
        let m = self.self_attn.trainable_parameters();
        if !m.is_empty() {
            out.insert("self_attn".into(), NestedValue::Map(m));
        }
        let m = self.post_attention_convolution.trainable_parameters();
        if !m.is_empty() {
            out.insert("post_attention_convolution".into(), NestedValue::Map(m));
        }
        let m = self.post_attention_layernorm.trainable_parameters();
        if !m.is_empty() {
            out.insert("post_attention_layernorm".into(), NestedValue::Map(m));
        }
        let m = self.mlp.trainable_parameters();
        if !m.is_empty() {
            out.insert("mlp".into(), NestedValue::Map(m));
        }
        let m = self.post_mlp_convolution.trainable_parameters();
        if !m.is_empty() {
            out.insert("post_mlp_convolution".into(), NestedValue::Map(m));
        }
        if let Some(mg) = &self.message_gates {
            let m = mg.trainable_parameters();
            if !m.is_empty() {
                out.insert("message_gates".into(), NestedValue::Map(m));
            }
        }
        out
    }

    fn parameters_mut(&mut self) -> ModuleParamMut<'_> {
        let mut out = ModuleParamMut::new();
        if let Some(ai) = &mut self.attention_input {
            out.insert(
                "attention_input".into(),
                NestedValue::Map(ai.parameters_mut()),
            );
        }
        out.insert(
            "mlp_input".into(),
            NestedValue::Map(self.mlp_input.parameters_mut()),
        );
        out.insert(
            "q_input_layernorm".into(),
            NestedValue::Map(self.q_input_layernorm.parameters_mut()),
        );
        if let Some(kn) = &mut self.k_input_layernorm {
            out.insert(
                "k_input_layernorm".into(),
                NestedValue::Map(kn.parameters_mut()),
            );
        }
        if let Some(vn) = &mut self.v_input_layernorm {
            out.insert(
                "v_input_layernorm".into(),
                NestedValue::Map(vn.parameters_mut()),
            );
        }
        out.insert(
            "self_attn".into(),
            NestedValue::Map(self.self_attn.parameters_mut()),
        );
        out.insert(
            "post_attention_convolution".into(),
            NestedValue::Map(self.post_attention_convolution.parameters_mut()),
        );
        out.insert(
            "post_attention_layernorm".into(),
            NestedValue::Map(self.post_attention_layernorm.parameters_mut()),
        );
        out.insert("mlp".into(), NestedValue::Map(self.mlp.parameters_mut()));
        out.insert(
            "post_mlp_convolution".into(),
            NestedValue::Map(self.post_mlp_convolution.parameters_mut()),
        );
        if let Some(mg) = &mut self.message_gates {
            out.insert(
                "message_gates".into(),
                NestedValue::Map(mg.parameters_mut()),
            );
        }
        out
    }

    fn freeze_parameters(&mut self, recursive: bool) {
        if let Some(ai) = &mut self.attention_input {
            ai.freeze_parameters(recursive);
        }
        self.mlp_input.freeze_parameters(recursive);
        self.q_input_layernorm.freeze_parameters(recursive);
        if let Some(kn) = &mut self.k_input_layernorm {
            kn.freeze_parameters(recursive);
        }
        if let Some(vn) = &mut self.v_input_layernorm {
            vn.freeze_parameters(recursive);
        }
        self.self_attn.freeze_parameters(recursive);
        self.post_attention_convolution.freeze_parameters(recursive);
        self.post_attention_layernorm.freeze_parameters(recursive);
        self.mlp.freeze_parameters(recursive);
        self.post_mlp_convolution.freeze_parameters(recursive);
        if let Some(mg) = &mut self.message_gates {
            mg.freeze_parameters(recursive);
        }
    }

    fn unfreeze_parameters(&mut self, recursive: bool) {
        if let Some(ai) = &mut self.attention_input {
            ai.unfreeze_parameters(recursive);
        }
        self.mlp_input.unfreeze_parameters(recursive);
        self.q_input_layernorm.unfreeze_parameters(recursive);
        if let Some(kn) = &mut self.k_input_layernorm {
            kn.unfreeze_parameters(recursive);
        }
        if let Some(vn) = &mut self.v_input_layernorm {
            vn.unfreeze_parameters(recursive);
        }
        self.self_attn.unfreeze_parameters(recursive);
        self.post_attention_convolution
            .unfreeze_parameters(recursive);
        self.post_attention_layernorm.unfreeze_parameters(recursive);
        self.mlp.unfreeze_parameters(recursive);
        self.post_mlp_convolution.unfreeze_parameters(recursive);
        if let Some(mg) = &mut self.message_gates {
            mg.unfreeze_parameters(recursive);
        }
    }

    fn all_frozen(&self) -> Option<bool> {
        let mut seen = false;
        let checks = [
            self.attention_input.as_ref().and_then(|m| m.all_frozen()),
            self.mlp_input.all_frozen(),
            self.q_input_layernorm.all_frozen(),
            self.k_input_layernorm.as_ref().and_then(|m| m.all_frozen()),
            self.v_input_layernorm.as_ref().and_then(|m| m.all_frozen()),
            self.self_attn.all_frozen(),
            self.post_attention_convolution.all_frozen(),
            self.post_attention_layernorm.all_frozen(),
            self.mlp.all_frozen(),
            self.post_mlp_convolution.all_frozen(),
            self.message_gates.as_ref().and_then(|m| m.all_frozen()),
        ];
        for c in checks.into_iter().flatten() {
            seen = true;
            if !c {
                return Some(false);
            }
        }
        seen.then_some(true)
    }

    fn any_frozen(&self) -> Option<bool> {
        let mut seen = false;
        let checks = [
            self.attention_input.as_ref().and_then(|m| m.any_frozen()),
            self.mlp_input.any_frozen(),
            self.q_input_layernorm.any_frozen(),
            self.k_input_layernorm.as_ref().and_then(|m| m.any_frozen()),
            self.v_input_layernorm.as_ref().and_then(|m| m.any_frozen()),
            self.self_attn.any_frozen(),
            self.post_attention_convolution.any_frozen(),
            self.post_attention_layernorm.any_frozen(),
            self.mlp.any_frozen(),
            self.post_mlp_convolution.any_frozen(),
            self.message_gates.as_ref().and_then(|m| m.any_frozen()),
        ];
        for c in checks.into_iter().flatten() {
            seen = true;
            if c {
                return Some(true);
            }
        }
        seen.then_some(false)
    }
}

impl VisitLinears for Inkling2DecoderLayer {
    fn visit_linears_mut(&mut self, prefix: &str, f: &mut dyn FnMut(&str, &mut nn::Linear)) {
        self.self_attn
            .visit_linears_mut(&child_path(prefix, "self_attn"), f);
        self.mlp.visit_linears_mut(&child_path(prefix, "mlp"), f);
        if let Some(mg) = &mut self.message_gates {
            mg.visit_linears_mut(&child_path(prefix, "message_gates"), f);
        }
    }
}

impl Inkling2DecoderLayer {
    /// Construct decoder layer `layer_idx`.
    pub fn new(config: &Inkling2TextConfig, layer_idx: usize) -> Result<Self, Exception> {
        let is_sliding = config.is_sliding_layer(layer_idx);
        let block_span = config.n_layers_per_attn_res_block.max(1);
        let is_block_boundary = layer_idx % block_span == 0;
        let attention_input = (layer_idx > 0).then(|| {
            Inkling2BlockAttentionResidual::new(
                config.hidden_size,
                if is_sliding { 1 } else { 3 },
                config.rms_norm_eps,
            )
        });
        let mlp_input =
            Inkling2BlockAttentionResidual::new(config.hidden_size, 1, config.rms_norm_eps);

        let q_input_layernorm = Inkling2RmsNorm::new(config.hidden_size, config.rms_norm_eps);
        let k_input_layernorm =
            (!is_sliding).then(|| Inkling2RmsNorm::new(config.hidden_size, config.rms_norm_eps));
        let v_input_layernorm =
            (!is_sliding).then(|| Inkling2RmsNorm::new(config.hidden_size, config.rms_norm_eps));

        let self_attn = Inkling2Attention::new(config, layer_idx)?;
        let post_attention_convolution =
            Inkling2ShortConvolution::new(config.hidden_size, config.sconv_kernel_size);
        let post_attention_layernorm =
            Inkling2RmsNorm::new(config.hidden_size, config.rms_norm_eps);
        let mlp = Inkling2SparseMoeBlock::new(config);
        let post_mlp_convolution =
            Inkling2ShortConvolution::new(config.hidden_size, config.sconv_kernel_size);

        let message_gates = match config.loop_schedule() {
            Some((start, end, _, gate_rank)) if layer_idx >= start && layer_idx < end => Some(
                Inkling2LayerMessageGates::new(config.hidden_size, gate_rank, config.rms_norm_eps)?,
            ),
            _ => None,
        };

        Ok(Self {
            layer_idx,
            is_sliding,
            is_block_boundary,
            attention_input,
            mlp_input,
            q_input_layernorm,
            k_input_layernorm,
            v_input_layernorm,
            self_attn,
            post_attention_convolution,
            post_attention_layernorm,
            mlp,
            post_mlp_convolution,
            message_gates,
        })
    }

    /// Run a single decoder layer pass.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        hidden_states: &Array,
        block_states: &Array,
        messages: Option<&[Array; 4]>,
        position_ids: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mut mamba_cache: Option<&mut MambaCache>,
        cache_layer_idx: usize,
    ) -> Result<Array, Exception> {
        let in_dtype = hidden_states.dtype_raw();
        let f32_code = Dtype::Float32.as_i32();
        let block_residual = hidden_states.clone();

        let (q_h, k_h, v_h) = if self.is_sliding {
            let attn_in = match &self.attention_input {
                Some(ai) => ai
                    .forward(block_states, hidden_states)
                    .into_iter()
                    .next()
                    .unwrap_or_else(|| hidden_states.clone()),
                None => hidden_states.clone(),
            };
            if let (Some([qm, km, vm, _]), Some(gates)) = (messages, self.message_gates.as_mut()) {
                let qg = gates.q.forward(&attn_in, qm)?;
                let kg = gates.k.forward(&attn_in, km)?;
                let vg = gates.v.forward(&attn_in, vm)?;
                (
                    self.q_input_layernorm.forward(&qg).as_dtype(in_dtype),
                    self.q_input_layernorm.forward(&kg).as_dtype(in_dtype),
                    self.q_input_layernorm.forward(&vg).as_dtype(in_dtype),
                )
            } else {
                let normed = self.q_input_layernorm.forward(&attn_in).as_dtype(in_dtype);
                (normed.clone(), normed.clone(), normed)
            }
        } else {
            let (mut q_raw, mut k_raw, mut v_raw) = match &self.attention_input {
                Some(ai) => {
                    let mut outs = ai.forward(block_states, hidden_states).into_iter();
                    let q = outs.next().expect("3 attention queries");
                    let k = outs.next().expect("3 attention queries");
                    let v = outs.next().expect("3 attention queries");
                    (q, k, v)
                }
                None => (
                    hidden_states.clone(),
                    hidden_states.clone(),
                    hidden_states.clone(),
                ),
            };
            if let (Some([qm, km, vm, _]), Some(gates)) = (messages, self.message_gates.as_mut()) {
                q_raw = gates.q.forward(&q_raw, qm)?;
                k_raw = gates.k.forward(&k_raw, km)?;
                v_raw = gates.v.forward(&v_raw, vm)?;
            }
            let k_norm = self
                .k_input_layernorm
                .as_ref()
                .expect("full layer has k_input_layernorm");
            let v_norm = self
                .v_input_layernorm
                .as_ref()
                .expect("full layer has v_input_layernorm");
            (
                self.q_input_layernorm.forward(&q_raw).as_dtype(in_dtype),
                k_norm.forward(&k_raw).as_dtype(in_dtype),
                v_norm.forward(&v_raw).as_dtype(in_dtype),
            )
        };

        let attn_out = self.self_attn.forward(
            &q_h,
            &k_h,
            &v_h,
            position_ids,
            mask,
            kv_cache,
            mamba_cache.as_deref_mut(),
            cache_layer_idx,
        )?;
        let conv_base = cache_layer_idx * 4;
        let attn_conv = self.post_attention_convolution.forward(
            &attn_out,
            mamba_cache.as_deref_mut(),
            conv_base + 2,
        )?;

        let attn_f32 = attn_conv.as_dtype(f32_code);
        let (local_blocks, residual, pre_mlp_h) = if self.is_block_boundary {
            let br_exp = block_residual.expand_dims(-2);
            let updated_blocks = if block_states.dim(2) == 0 {
                br_exp
            } else {
                concatenate_axis(&[block_states, &br_exp], -2)
            };
            (updated_blocks, attn_f32.clone(), attn_f32)
        } else {
            let summed = block_residual.as_dtype(f32_code).add(&attn_f32);
            (block_states.clone(), summed.clone(), summed)
        };

        let mut mlp_in = self
            .mlp_input
            .forward(&local_blocks, &pre_mlp_h)
            .into_iter()
            .next()
            .expect("1 mlp query");
        if let (Some([_, _, _, mm]), Some(gates)) = (messages, self.message_gates.as_mut()) {
            mlp_in = gates.mlp.forward(&mlp_in, mm)?;
        }
        let mlp_normed = self
            .post_attention_layernorm
            .forward(&mlp_in)
            .as_dtype(in_dtype);
        let mlp_out = self.mlp.forward(&mlp_normed)?;
        let mlp_conv = self
            .post_mlp_convolution
            .forward(&mlp_out, mamba_cache, conv_base + 3)?;

        Ok(residual
            .add(&mlp_conv.as_dtype(f32_code))
            .as_dtype(in_dtype))
    }
}

fn append_block_state(block_states: &Array, state: &Array) -> Array {
    let exp = state.expand_dims(-2);
    if block_states.dim(2) == 0 {
        exp
    } else {
        concatenate_axis(&[block_states, &exp], -2)
    }
}

/// Looped Inkling 2 decoder backbone (`model.llm.*` minus unembed).
#[derive(Debug, Clone)]
pub struct Inkling2TextModel {
    /// Padded vocabulary embedding table `[vocab_size, hidden_size]`.
    pub embed_tokens: nn::Embedding,
    /// Post-embedding RMSNorm (`model.llm.embed_norm`, `Bfloat16` 1D weight).
    pub embed_norm: Inkling2RmsNorm,
    /// Physical decoder layers (`0..num_hidden_layers`).
    pub layers: Vec<Inkling2DecoderLayer>,
    /// Cross-pass loop message retriever (`None` when unlooped).
    pub message_input: Option<Inkling2MessageAttentionResidual>,
    /// Final block-attention residual query before `norm`.
    pub final_input: Inkling2BlockAttentionResidual,
    /// Final RMSNorm (`model.llm.norm`).
    pub norm: Inkling2RmsNorm,
    /// Text configuration.
    pub config: Inkling2TextConfig,
}

// Keep `embed_norm` first so `ModuleParameters` sorted iteration yields a Bfloat16
// parameter before `final_input` / `message_input` (whose queries are Float32).
impl_module_params!(
    Inkling2TextModel;
    embed_norm, embed_tokens, final_input, message_input, norm, layers
);

impl Inkling2TextModel {
    /// Construct a text backbone from `config`.
    pub fn new(config: Inkling2TextConfig) -> Result<Self, Exception> {
        let embed_tokens = nn::Embedding::new(config.vocab_size, config.hidden_size)?;
        let embed_norm = Inkling2RmsNorm::new(config.hidden_size, config.rms_norm_eps);
        let norm = Inkling2RmsNorm::new(config.hidden_size, config.rms_norm_eps);
        let final_input =
            Inkling2BlockAttentionResidual::new(config.hidden_size, 1, config.rms_norm_eps);

        let message_input = config.loop_schedule().map(|(start, end, _, _)| {
            Inkling2MessageAttentionResidual::new(
                end.saturating_sub(start),
                config.hidden_size,
                config.rms_norm_eps,
            )
        });

        let layers = (0..config.physical_num_layers())
            .map(|idx| Inkling2DecoderLayer::new(&config, idx))
            .collect::<Result<Vec<_>, _>>()?;

        Ok(Self {
            embed_tokens,
            embed_norm,
            layers,
            message_input,
            final_input,
            norm,
            config,
        })
    }

    /// Look up token embeddings and apply `embed_norm`.
    pub fn embed_tokens(&mut self, input_ids: &Array) -> Result<Array, Exception> {
        let emb = Module::forward(&mut self.embed_tokens, input_ids)?;
        Ok(self.embed_norm.forward(&emb))
    }

    /// Forward pass from input token IDs `[B, T]`.
    pub fn forward_with_cache(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
    ) -> Result<Array, Exception> {
        let inputs_embeds = self.embed_tokens(input_ids)?;
        self.forward_embeddings_with_cache(inputs_embeds, mask, kv_cache, mamba_cache)
    }

    /// Forward pass from pre-merged embeddings `[B, T, D]` (used by multimodal prefill).
    pub fn forward_embeddings_with_cache(
        &mut self,
        inputs_embeds: Array,
        mask: Option<&Array>,
        mut kv_cache: Option<&mut KVCache>,
        mut mamba_cache: Option<&mut MambaCache>,
    ) -> Result<Array, Exception> {
        let in_dtype = inputs_embeds.dtype_raw();
        let batch = inputs_embeds.dim(0);
        let seq_len = inputs_embeds.dim(1);

        // Read `past_seen` before layer 0 mutates the cache (see KVCache::rope_offset_for doc).
        let past_seen = kv_cache
            .as_deref()
            .map(|c| c.rope_offset_for(0))
            .unwrap_or(0);
        let position_ids = build_position_ids(batch, seq_len, past_seen);

        let mut hidden_states = inputs_embeds;
        let mut block_states =
            Array::zeros(&[batch, seq_len, 0, self.config.hidden_size], in_dtype);

        if let Some((loop_start, loop_end, num_passes, _)) = self.config.loop_schedule() {
            let physical_layers = self.layers.len();
            let num_loop_layers = loop_end - loop_start;

            // 1. Pre-loop layers
            for (idx, layer) in self.layers[..loop_start].iter_mut().enumerate() {
                let next = layer.forward(
                    &hidden_states,
                    &block_states,
                    None,
                    &position_ids,
                    mask,
                    kv_cache.as_deref_mut(),
                    mamba_cache.as_deref_mut(),
                    idx,
                )?;
                if layer.is_block_boundary {
                    block_states = append_block_state(&block_states, &hidden_states);
                }
                hidden_states = next;
            }

            let pre_loop_hidden = hidden_states.clone();
            let pre_loop_blocks = block_states.clone();
            let num_pre_loop_blocks = pre_loop_blocks.dim(2);

            // 2. First pass through looped layers
            for (offset, layer) in self.layers[loop_start..loop_end].iter_mut().enumerate() {
                let layer_idx = loop_start + offset;
                let next = layer.forward(
                    &hidden_states,
                    &block_states,
                    None,
                    &position_ids,
                    mask,
                    kv_cache.as_deref_mut(),
                    mamba_cache.as_deref_mut(),
                    layer_idx,
                )?;
                if layer.is_block_boundary {
                    block_states = append_block_state(&block_states, &hidden_states);
                }
                hidden_states = next;
            }

            // 3. Subsequent loop passes receive cross-pass messages from previous pass blocks
            for loop_idx in 1..num_passes {
                // +1 skips the boundary block appended at `loop_start`.
                let prev_blocks = slice_axis(
                    &block_states,
                    2,
                    num_pre_loop_blocks + 1,
                    block_states.dim(2),
                );
                let prev_hidden = hidden_states;
                hidden_states = pre_loop_hidden.clone();
                block_states = pre_loop_blocks.clone();

                let cache_base = physical_layers + (loop_idx - 1) * num_loop_layers;
                for (loop_layer_idx, layer) in
                    self.layers[loop_start..loop_end].iter_mut().enumerate()
                {
                    let msgs = self
                        .message_input
                        .as_ref()
                        .expect("loop schedule requires message_input")
                        .forward(&prev_blocks, &prev_hidden, loop_layer_idx);
                    let next = layer.forward(
                        &hidden_states,
                        &block_states,
                        Some(&msgs),
                        &position_ids,
                        mask,
                        kv_cache.as_deref_mut(),
                        mamba_cache.as_deref_mut(),
                        cache_base + loop_layer_idx,
                    )?;
                    if layer.is_block_boundary {
                        block_states = append_block_state(&block_states, &hidden_states);
                    }
                    hidden_states = next;
                }
            }

            // 4. Post-loop layers
            for (offset, layer) in self.layers[loop_end..].iter_mut().enumerate() {
                let layer_idx = loop_end + offset;
                let next = layer.forward(
                    &hidden_states,
                    &block_states,
                    None,
                    &position_ids,
                    mask,
                    kv_cache.as_deref_mut(),
                    mamba_cache.as_deref_mut(),
                    layer_idx,
                )?;
                if layer.is_block_boundary {
                    block_states = append_block_state(&block_states, &hidden_states);
                }
                hidden_states = next;
            }
        } else {
            for (idx, layer) in self.layers.iter_mut().enumerate() {
                let next = layer.forward(
                    &hidden_states,
                    &block_states,
                    None,
                    &position_ids,
                    mask,
                    kv_cache.as_deref_mut(),
                    mamba_cache.as_deref_mut(),
                    idx,
                )?;
                if layer.is_block_boundary {
                    block_states = append_block_state(&block_states, &hidden_states);
                }
                hidden_states = next;
            }
        }

        let final_h = self
            .final_input
            .forward(&block_states, &hidden_states)
            .into_iter()
            .next()
            .expect("1 output query");
        Ok(self.norm.forward(&final_h).as_dtype(in_dtype))
    }
}

/// Inkling 2 / Inkling 2 Loop causal language model with softcapped unembedding head.
#[derive(Debug, Clone)]
pub struct Inkling2ForCausalLM {
    /// Text decoder trunk.
    pub model: Inkling2TextModel,
    /// Untied output projection `[unpadded_vocab_size, hidden_size]`.
    pub lm_head: nn::Linear,
    /// Text configuration.
    pub config: Inkling2TextConfig,
}

impl_module_params!(Inkling2ForCausalLM; model, lm_head);

impl Inkling2ForCausalLM {
    /// Construct an Inkling 2 causal LM from `config`.
    pub fn new(config: Inkling2TextConfig) -> Result<Self, Exception> {
        let lm_head = nn::LinearBuilder::new(config.hidden_size, config.unpadded_vocab_size)
            .bias(false)
            .build()?;
        let model = Inkling2TextModel::new(config.clone())?;
        Ok(Self {
            model,
            lm_head,
            config,
        })
    }

    /// Reference to the model configuration.
    pub fn config(&self) -> &Inkling2TextConfig {
        &self.config
    }

    /// Compute normalized token embeddings `[B, T, D]`.
    pub fn embed_tokens(&mut self, input_ids: &Array) -> Result<Array, Exception> {
        self.model.embed_tokens(input_ids)
    }

    fn project_logits(&mut self, h: &Array) -> Result<Array, Exception> {
        let raw = self.lm_head.forward(h).as_dtype(Dtype::Float32.as_i32());
        Ok(softcap(&raw, self.config.final_logit_softcapping))
    }

    /// Uncached forward pass returning logits `[B, T, unpadded_vocab_size]`.
    pub fn forward(&mut self, input_ids: &Array, mask: Option<&Array>) -> Result<Array, Exception> {
        self.forward_with_cache(input_ids, mask, None, None)
    }

    /// Forward pass returning normalized hidden states `[B, T, D]` before `lm_head`.
    pub fn forward_hidden(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
    ) -> Result<Array, Exception> {
        self.model
            .forward_with_cache(input_ids, mask, kv_cache, mamba_cache)
    }

    /// Cached forward pass returning full sequence logits `[B, T, unpadded_vocab_size]`.
    pub fn forward_with_cache(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
    ) -> Result<Array, Exception> {
        let h = self
            .model
            .forward_with_cache(input_ids, mask, kv_cache, mamba_cache)?;
        self.project_logits(&h)
    }

    /// Cached forward pass returning only the last position's logits `[B, 1, unpadded_vocab_size]`.
    pub fn forward_with_cache_last(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
    ) -> Result<Array, Exception> {
        let h = self
            .model
            .forward_with_cache(input_ids, mask, kv_cache, mamba_cache)?;
        self.project_logits(&pmetal_runtime::decode::last_token_hidden(&h))
    }

    /// Forward pass from pre-merged embeddings returning full logits.
    pub fn forward_embeddings_with_cache(
        &mut self,
        embeddings: Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
    ) -> Result<Array, Exception> {
        let h =
            self.model
                .forward_embeddings_with_cache(embeddings, mask, kv_cache, mamba_cache)?;
        self.project_logits(&h)
    }

    /// Forward pass from pre-merged embeddings returning last-position logits `[B, 1, V]`.
    pub fn forward_embeddings_with_cache_last(
        &mut self,
        embeddings: Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
    ) -> Result<Array, Exception> {
        let h =
            self.model
                .forward_embeddings_with_cache(embeddings, mask, kv_cache, mamba_cache)?;
        self.project_logits(&pmetal_runtime::decode::last_token_hidden(&h))
    }

    /// Cloned output projection weight `[unpadded_vocab_size, hidden_size]`.
    pub fn lm_head_weight(&self) -> Array {
        self.lm_head.weight.as_ref().clone()
    }

    /// Allocate a [`KVCache`] sized for all logical layers (physical + extra loop passes),
    /// honoring heterogeneous `swa_num_key_value_heads` / `swa_head_dim` and per-layer
    /// sliding windows.
    pub fn create_cache(&self, max_seq_len: usize) -> KVCache {
        let physical = self.config.physical_num_layers();
        let num_layers = self.config.total_num_hidden_layers();
        let loop_sched = self.config.loop_schedule();
        let phys_of = |slot: usize| -> usize {
            if slot < physical {
                slot
            } else if let Some((start, end, _, _)) = loop_sched {
                let len = end.saturating_sub(start).max(1);
                start + ((slot - physical) % len)
            } else {
                slot % physical.max(1)
            }
        };
        let cfg_ref = &self.config;
        let swa = (self.config.sliding_window_size > 0)
            .then_some(self.config.sliding_window_size as usize);
        let cfg = KVCacheConfig::new(
            num_layers,
            max_seq_len,
            self.config.num_key_value_heads as usize,
            self.config.head_dim as usize,
        )
        .with_dtype(Dtype::Bfloat16)
        .with_layer_shapes(|slot| {
            let p = phys_of(slot);
            let (_, n_kv, hd) = cfg_ref.layer_attention_dims(p);
            (n_kv as usize, hd as usize, hd as usize)
        })
        .with_layer_windows(|slot| {
            let p = phys_of(slot);
            if cfg_ref.is_sliding_layer(p) {
                swa
            } else {
                None
            }
        });
        KVCache::new(cfg)
    }

    /// Allocate a [`MambaCache`] holding 4 causal convolution slots per logical layer execution.
    pub fn create_mamba_cache(&self) -> MambaCache {
        MambaCache::new(self.config.conv_cache_slots())
    }

    /// Evaluate all parameters including packed NVFP4/MXFP8 routed expert arrays.
    pub fn eval(&self) -> Result<(), Exception> {
        for layer in &self.model.layers {
            layer.mlp.experts.eval()?;
        }
        let params = self.flatten_params();
        let arrays: Vec<Array> = params.values().cloned().collect();
        for chunk in arrays.chunks(128) {
            pmetal_runtime::compat::transforms::eval(chunk.iter())?;
        }
        Ok(())
    }

    /// Collect flattened named parameters (primarily for introspection).
    pub fn named_parameters(&self) -> HashMap<String, Array> {
        self.flatten_params()
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect()
    }
}

crate::impl_moe_offloadable!(
    Inkling2ForCausalLM,
    requires: |this| this.model.layers.iter().any(|l| l.mlp.is_placeholder()),
    offloaded: |this| this
        .model
        .layers
        .iter()
        .find_map(|l| l.mlp.offloaded_experts()),
    attach: |this, experts_dir, options| {
        let expected = this.config.n_routed_experts as usize;
        let moe_layers: Vec<(usize, _)> = this
            .model
            .layers
            .iter_mut()
            .enumerate()
            .map(|(i, l)| (i, &mut l.mlp))
            .collect();
        crate::common::moe_offload::attach_gated_offload_with_options(
            "Inkling 2",
            experts_dir,
            options,
            expected,
            moe_layers,
            |mlp, layer_idx, experts| mlp.attach_offload(layer_idx, experts),
        )
    },
);

impl CausalLMModel for Inkling2ForCausalLM {
    type Config = Inkling2TextConfig;

    fn new(config: Self::Config) -> Result<Self, Exception> {
        Self::new(config)
    }

    fn forward(&mut self, input_ids: &Array, mask: Option<&Array>) -> Result<Array, Exception> {
        Self::forward(self, input_ids, mask)
    }

    fn config(&self) -> &Self::Config {
        Self::config(self)
    }

    fn eval(&self) -> Result<(), Exception> {
        Self::eval(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use layers::{Inkling2DynamicShortConvolution, Inkling2Experts, Inkling2ShortConvolution};
    use loader::deinterleave_w13;
    use pmetal_runtime::QuantizedMode;
    use pmetal_runtime::compat::ops::{slice_axis, stack_axis};
    use pmetal_runtime::native_moe;
    use pmetal_runtime::native_weight::{LayerWeight, QuantParams};

    fn filled_array(shape: &[i32], seed: u32, scale: f32) -> Array {
        let len: usize = shape.iter().map(|&d| d as usize).product();
        let vals: Vec<f32> = (0..len)
            .map(|i| {
                let v = ((i as u32).wrapping_mul(2654435761).wrapping_add(seed)) % 997;
                ((v as f32 / 997.0) - 0.5) * 2.0 * scale
            })
            .collect();
        Array::from_f32_slice(&vals, shape)
    }

    fn max_abs_diff(a: &Array, b: &Array) -> f32 {
        let a_f32 = a.as_dtype(Dtype::Float32.as_i32());
        let b_f32 = b.as_dtype(Dtype::Float32.as_i32());
        let diff = a_f32.subtract(&b_f32).abs();
        diff.eval();
        let slice = diff.as_slice::<f32>();
        slice.iter().copied().fold(0.0f32, f32::max)
    }

    #[test]
    fn config_parses_inkling2_mini_and_base() {
        let mini_json = r#"{
            "model_type": "inkling2_loop",
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "eos_token_id": 200006,
            "image_token_id": 200054,
            "text_config": {
                "model_type": "inkling2_loop_text",
                "hidden_size": 2304,
                "num_hidden_layers": 24,
                "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
                "loop_config": {
                    "core_start": 6,
                    "core_end": 18,
                    "num_passes": 3,
                    "gate_rank": 64,
                    "is_varloop": false
                },
                "vocab_size": 201024,
                "unpadded_vocab_size": 200058
            },
            "vision_config": {
                "model_type": "inkling2_vision",
                "hidden_size": 1024,
                "num_hidden_layers": 23
            }
        }"#;
        let cfg = Inkling2Config::from_config_json(mini_json).unwrap();
        let text_cfg = cfg.text_config.unwrap();
        assert_eq!(text_cfg.physical_num_layers(), 24);
        assert_eq!(text_cfg.total_num_hidden_layers(), 48);
        assert_eq!(text_cfg.conv_cache_slots(), 192);
        assert_eq!(cfg.image_token_id, 200054);
        assert_eq!(text_cfg.eos_token_id, Some(200006));
        assert!(text_cfg.is_sliding_layer(0));
        assert!(!text_cfg.is_sliding_layer(5));
        assert!(!text_cfg.is_sliding_layer(11));
        assert!(!text_cfg.is_sliding_layer(17));
        assert!(!text_cfg.is_sliding_layer(23));

        let base_json = r#"{
            "model_type": "inkling2_loop",
            "eos_token_id": 199999,
            "text_config": {
                "model_type": "inkling2_loop_text",
                "num_hidden_layers": 24,
                "model_max_length": 524288
            }
        }"#;
        let base_cfg = Inkling2Config::from_config_json(base_json).unwrap();
        let base_text = base_cfg.text_config.unwrap();
        assert_eq!(base_text.eos_token_id, Some(199999));
        assert_eq!(base_text.max_position_embeddings, 524288);
        assert_eq!(base_text.total_num_hidden_layers(), 48);
    }

    #[test]
    fn short_convs_prefill_vs_decode_parity() {
        let channels = 16;
        let kernel = 4;
        let seq_len = 7;

        let mut static_conv = Inkling2ShortConvolution::new(channels, kernel);
        static_conv.weight.value = filled_array(&[channels, kernel], 11, 0.5);

        let x = filled_array(&[1, seq_len, channels], 23, 0.8);
        let full_out = static_conv.forward(&x, None, 0).unwrap();

        let mut mc = MambaCache::new(2);
        let mut step_outs = Vec::new();
        for t in 0..seq_len {
            let xt = slice_axis(&x, 1, t, t + 1);
            step_outs.push(static_conv.forward(&xt, Some(&mut mc), 0).unwrap());
        }
        let step_refs: Vec<&Array> = step_outs.iter().collect();
        let cat_out = concatenate_axis(&step_refs, 1);
        assert!(
            max_abs_diff(&full_out, &cat_out) < 1e-5,
            "static sconv prefill vs decode mismatch: {}",
            max_abs_diff(&full_out, &cat_out)
        );

        let mut dyn_conv = Inkling2DynamicShortConvolution::new(channels, 12, 4, kernel).unwrap();
        dyn_conv.static_weight.value = filled_array(&[kernel, channels], 31, 0.4);
        dyn_conv.weight_proj.weight.value = filled_array(&[4 * kernel, 12], 41, 0.3);
        let dyn_in = filled_array(&[1, seq_len, 12], 51, 0.7);
        let dyn_full = dyn_conv.forward(&x, &dyn_in, None, 1).unwrap();

        let mut dyn_steps = Vec::new();
        for t in 0..seq_len {
            let xt = slice_axis(&x, 1, t, t + 1);
            let dt = slice_axis(&dyn_in, 1, t, t + 1);
            dyn_steps.push(dyn_conv.forward(&xt, &dt, Some(&mut mc), 1).unwrap());
        }
        let dyn_refs: Vec<&Array> = dyn_steps.iter().collect();
        let dyn_cat = concatenate_axis(&dyn_refs, 1);
        assert!(
            max_abs_diff(&dyn_full, &dyn_cat) < 1e-5,
            "dynamic sconv prefill vs decode mismatch: {}",
            max_abs_diff(&dyn_full, &dyn_cat)
        );
    }

    #[test]
    fn deinterleave_and_quantized_experts_nvfp4_and_mxfp8() {
        let e = 4i32;
        let hidden = 64i32;
        let inter = 32i32;

        // Verify deinterleave_w13 recovers even/odd interleaved slices.
        let gate_ref = filled_array(&[e, inter, hidden], 7, 1.0);
        let up_ref = filled_array(&[e, inter, hidden], 19, 1.0);
        let pairs =
            stack_axis(&[gate_ref.clone(), up_ref.clone()], 2).reshape(&[e, 2 * inter, hidden]);
        let (g_dec, u_dec) = deinterleave_w13(&pairs).unwrap();
        assert_eq!(max_abs_diff(&gate_ref, &g_dec), 0.0);
        assert_eq!(max_abs_diff(&up_ref, &u_dec), 0.0);

        let down_ref = filled_array(&[e, hidden, inter], 29, 0.8);

        // 1. NVFP4 with per-expert tensor scales (ungrouped tokens=1 & grouped tokens=20)
        let nv_params = QuantParams::defaults_for(QuantizedMode::Nvfp4);
        let (gw, gs) =
            gate_ref.quantize_weights_mode(nv_params.group_size, nv_params.bits, nv_params.mode);
        let (uw, us) =
            up_ref.quantize_weights_mode(nv_params.group_size, nv_params.bits, nv_params.mode);
        let (dw, ds) =
            down_ref.quantize_weights_mode(nv_params.group_size, nv_params.bits, nv_params.mode);
        let w13_ts = Array::from_f32_slice(&[0.5, 1.25, 0.75, 1.5], &[e]);
        let w2_ts = Array::from_f32_slice(&[1.1, 0.6, 1.4, 0.9], &[e]);

        let nv_experts = Inkling2Experts {
            gate: LayerWeight::new_scaled(
                gw.clone(),
                Some(gs.clone()),
                None,
                Some(w13_ts.clone()),
                nv_params,
            ),
            up: LayerWeight::new_scaled(
                uw.clone(),
                Some(us.clone()),
                None,
                Some(w13_ts.clone()),
                nv_params,
            ),
            down: LayerWeight::new_scaled(
                dw.clone(),
                Some(ds.clone()),
                None,
                Some(w2_ts.clone()),
                nv_params,
            ),
            gate_softcap: 4.0,
            up_softcap: 25.0,
        };

        let g_dense_nv = gw
            .dequantize_mode(
                &gs,
                None,
                nv_params.group_size,
                nv_params.bits,
                nv_params.mode,
            )
            .multiply(&w13_ts.reshape(&[e, 1, 1]))
            .swap_axes(-1, -2);
        let u_dense_nv = uw
            .dequantize_mode(
                &us,
                None,
                nv_params.group_size,
                nv_params.bits,
                nv_params.mode,
            )
            .multiply(&w13_ts.reshape(&[e, 1, 1]))
            .swap_axes(-1, -2);
        let d_dense_nv = dw
            .dequantize_mode(
                &ds,
                None,
                nv_params.group_size,
                nv_params.bits,
                nv_params.mode,
            )
            .multiply(&w2_ts.reshape(&[e, 1, 1]))
            .swap_axes(-1, -2);
        let dense_nv_experts = Inkling2Experts {
            gate: LayerWeight::Dense(g_dense_nv),
            up: LayerWeight::Dense(u_dense_nv),
            down: LayerWeight::Dense(d_dense_nv),
            gate_softcap: 4.0,
            up_softcap: 25.0,
        };

        for tokens in [1i32, 20i32] {
            let x = filled_array(&[tokens, hidden], 101 + tokens as u32, 0.5);
            let idx_vals: Vec<u32> = (0..tokens * 2).map(|i| ((i * 3 + 1) % e) as u32).collect();
            let inds = Array::from_u32_slice(&idx_vals, &[tokens, 2]);
            let weights = Array::from_f32_slice(&vec![0.5; (tokens * 2) as usize], &[tokens, 2]);
            let got = nv_experts.forward(&x, &inds, &weights);
            let expected = dense_nv_experts.forward(&x, &inds, &weights);
            let diff = max_abs_diff(&got, &expected);
            assert!(
                diff < 1e-3,
                "NVFP4 MoE mismatch for tokens={tokens}: {diff}"
            );
        }

        // 2. MXFP8 (group=32, bits=8, no tensor_scale)
        let mx_params = QuantParams::defaults_for(QuantizedMode::Mxfp8);
        let (mgw, mgs) =
            gate_ref.quantize_weights_mode(mx_params.group_size, mx_params.bits, mx_params.mode);
        let (muw, mus) =
            up_ref.quantize_weights_mode(mx_params.group_size, mx_params.bits, mx_params.mode);
        let (mdw, mds) =
            down_ref.quantize_weights_mode(mx_params.group_size, mx_params.bits, mx_params.mode);
        let mx_experts = Inkling2Experts {
            gate: LayerWeight::new_scaled(mgw.clone(), Some(mgs.clone()), None, None, mx_params),
            up: LayerWeight::new_scaled(muw.clone(), Some(mus.clone()), None, None, mx_params),
            down: LayerWeight::new_scaled(mdw.clone(), Some(mds.clone()), None, None, mx_params),
            gate_softcap: 4.0,
            up_softcap: 25.0,
        };
        let dense_mx_experts = Inkling2Experts {
            gate: LayerWeight::Dense(
                mgw.dequantize_mode(
                    &mgs,
                    None,
                    mx_params.group_size,
                    mx_params.bits,
                    mx_params.mode,
                )
                .swap_axes(-1, -2),
            ),
            up: LayerWeight::Dense(
                muw.dequantize_mode(
                    &mus,
                    None,
                    mx_params.group_size,
                    mx_params.bits,
                    mx_params.mode,
                )
                .swap_axes(-1, -2),
            ),
            down: LayerWeight::Dense(
                mdw.dequantize_mode(
                    &mds,
                    None,
                    mx_params.group_size,
                    mx_params.bits,
                    mx_params.mode,
                )
                .swap_axes(-1, -2),
            ),
            gate_softcap: 4.0,
            up_softcap: 25.0,
        };
        let x = filled_array(&[20, hidden], 77, 0.5);
        let idx_vals: Vec<u32> = (0..40).map(|i| (i % e as usize) as u32).collect();
        let inds = Array::from_u32_slice(&idx_vals, &[20, 2]);
        let weights = Array::from_f32_slice(&[0.5; 40], &[20, 2]);
        let mx_diff = max_abs_diff(
            &mx_experts.forward(&x, &inds, &weights),
            &dense_mx_experts.forward(&x, &inds, &weights),
        );
        assert!(mx_diff < 1e-3, "MXFP8 MoE mismatch: {mx_diff}");

        let _ = native_moe::GROUPING_THRESHOLD;
    }

    #[test]
    fn tiny_looped_model_prefill_vs_decode_parity() {
        let cfg = Inkling2TextConfig {
            model_type: "inkling2_loop_text".to_string(),
            vocab_size: 32,
            unpadded_vocab_size: 29,
            hidden_size: 32,
            num_hidden_layers: 6,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            swa_num_attention_heads: Some(4),
            swa_num_key_value_heads: Some(2),
            swa_head_dim: Some(8),
            sliding_window_size: 4,
            d_rel: 4,
            rel_extent: 8,
            log_scaling_n_floor: 8,
            log_scaling_alpha: 0.1,
            rms_norm_eps: 1e-6,
            sconv_kernel_size: 4,
            max_position_embeddings: 64,
            n_routed_experts: 4,
            num_experts_per_tok: 2,
            intermediate_size: 16,
            route_scale: 2.0,
            qk_l2_clip_threshold: 10.0,
            rel_l2_clip_threshold: 8.0,
            n_layers_per_attn_res_block: 2,
            mlp_gate_softcap: 4.0,
            mlp_up_softcap: 25.0,
            final_logit_softcapping: 30.0,
            local_layer_ids: Some(vec![0, 2, 4]),
            layer_types: None,
            loop_config: Some(Inkling2LoopSchedule {
                core_start: 2,
                core_end: 4,
                num_passes: 3,
                gate_rank: 8,
                is_varloop: false,
            }),
            loop_layer_index_start: None,
            loop_layer_index_end: None,
            loop_num_passes: None,
            loop_gate_rank: None,
            eos_token_id: Some(0),
            torch_dtype: Some("float32".to_string()),
        };

        let mut model = Inkling2ForCausalLM::new(cfg.clone()).unwrap();
        let f32_code = Dtype::Float32.as_i32();
        let mut seed = 100u32;
        let mut next_arr = |shape: &[i32], scale: f32| {
            seed += 17;
            filled_array(shape, seed, scale)
        };

        model.model.embed_tokens.weight.value = next_arr(&[32, 32], 0.3);
        model.model.embed_norm.weight.value = Array::ones(&[32], f32_code);
        model.model.norm.weight.value = Array::ones(&[32], f32_code);
        model.model.final_input.query.value = next_arr(&[1, 32], 0.1);
        model.lm_head.weight.value = next_arr(&[29, 32], 0.2);
        if let Some(mi) = model.model.message_input.as_mut() {
            mi.query.value = next_arr(&[2, 4, 32], 0.1);
        }

        for layer in &mut model.model.layers {
            if let Some(ai) = layer.attention_input.as_mut() {
                ai.query.value = next_arr(&[ai.num_queries, 32], 0.1);
            }
            layer.mlp_input.query.value = next_arr(&[1, 32], 0.1);
            layer.q_input_layernorm.weight.value = Array::ones(&[32], f32_code);
            if let Some(kn) = layer.k_input_layernorm.as_mut() {
                kn.weight.value = Array::ones(&[32], f32_code);
            }
            if let Some(vn) = layer.v_input_layernorm.as_mut() {
                vn.weight.value = Array::ones(&[32], f32_code);
            }
            layer.post_attention_layernorm.weight.value = Array::ones(&[32], f32_code);
            layer.post_attention_convolution.weight.value = next_arr(&[32, 4], 0.1);
            layer.post_mlp_convolution.weight.value = next_arr(&[32, 4], 0.1);

            let attn = &mut layer.self_attn;
            attn.q_proj.weight.value = next_arr(&[32, 32], 0.15);
            attn.k_proj.weight.value = next_arr(&[16, 32], 0.15);
            attn.v_proj.weight.value = next_arr(&[16, 32], 0.15);
            attn.o_proj.weight.value = next_arr(&[32, 32], 0.15);
            attn.gate_proj.weight.value = next_arr(&[32, 32], 0.15);
            attn.sink_proj.weight.value = next_arr(&[4, 32], 0.1);
            attn.q_scale.value = Array::ones(&[4, 8], f32_code);
            attn.relative_position_bias.linear.weight.value = next_arr(&[16, 32], 0.1);
            attn.relative_position_bias.scale.value = Array::ones(&[4, 4], f32_code);
            let extent = attn.relative_position_bias.rel_extent;
            attn.relative_position_bias.proj.value = next_arr(&[4, extent], 0.1);

            for kv_conv in [&mut attn.k_sconv, &mut attn.v_sconv] {
                match kv_conv {
                    layers::Inkling2KVConv::Static(sc) => {
                        sc.weight.value = next_arr(&[16, 4], 0.1);
                    }
                    layers::Inkling2KVConv::Dynamic(dc) => {
                        dc.static_weight.value = next_arr(&[4, 16], 0.1);
                        dc.weight_proj.weight.value = next_arr(&[8, 32], 0.1);
                    }
                }
            }

            if let Some(gates) = layer.message_gates.as_mut() {
                for g in [&mut gates.q, &mut gates.k, &mut gates.v, &mut gates.mlp] {
                    g.down_proj.weight.value = next_arr(&[8, 64], 0.1);
                    g.forget_gate_proj.weight.value = next_arr(&[32, 8], 0.1);
                    g.message_gate_proj.weight.value = next_arr(&[32, 8], 0.1);
                }
            }

            layer.mlp.gate.weight.value = next_arr(&[4, 32], 0.2);
            layer.mlp.gate.e_score_correction_bias.value = next_arr(&[4], 0.05);
            let ge = next_arr(&[4, 16, 32], 0.2);
            let ue = next_arr(&[4, 16, 32], 0.2);
            let de = next_arr(&[4, 32, 16], 0.2);
            layer.mlp.experts = Inkling2Experts::from_dense(ge, ue, de, 4.0, 25.0);
        }

        model.eval().unwrap();

        let tokens = [3u32, 7, 1, 14, 22, 9, 5];
        let input_ids = Array::from_slice(&tokens.map(|t| t as i32), &[1, tokens.len() as i32]);
        let full_logits = model.forward(&input_ids, None).unwrap();

        let mut kv_cache = model.create_cache(64);
        let mut mamba_cache = model.create_mamba_cache();
        assert_eq!(kv_cache.config().num_layers, 10); // 6 physical + (3-1)*2 looped = 10
        assert_eq!(mamba_cache.num_layers(), 40);

        let prefill_vec: Vec<i32> = tokens[..5].iter().map(|&t| t as i32).collect();
        let prefill_ids = Array::from_slice(&prefill_vec, &[1, 5]);
        let prefill_logits = model
            .forward_with_cache(
                &prefill_ids,
                None,
                Some(&mut kv_cache),
                Some(&mut mamba_cache),
            )
            .unwrap();
        let d0 = max_abs_diff(&slice_axis(&full_logits, 1, 0, 5), &prefill_logits);
        assert!(d0 < 1e-4, "prefill logits mismatch: {d0}");

        for (pos, &tok_id) in tokens.iter().enumerate().skip(5) {
            let tok = Array::from_slice(&[tok_id as i32], &[1, 1]);
            let step_logits = model
                .forward_with_cache(&tok, None, Some(&mut kv_cache), Some(&mut mamba_cache))
                .unwrap();
            let ref_step = slice_axis(&full_logits, 1, pos as i32, (pos + 1) as i32);
            let diff = max_abs_diff(&ref_step, &step_logits);
            assert!(diff < 1e-4, "decode step pos={pos} mismatch: {diff}");
        }
    }

    #[test]
    fn inkling2_freeze_semantics_experts_exposure_and_heterogeneous_cache() {
        let cfg = Inkling2TextConfig {
            vocab_size: 64,
            unpadded_vocab_size: 64,
            hidden_size: 32,
            intermediate_size: 16,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            swa_num_attention_heads: Some(4),
            swa_num_key_value_heads: Some(1),
            swa_head_dim: Some(16),
            sliding_window_size: 8,
            layer_types: Some(vec![
                "hybrid_sliding".to_string(),
                "hybrid_full".to_string(),
            ]),
            n_routed_experts: 4,
            num_experts_per_tok: 2,
            ..Default::default()
        };

        let mut model = Inkling2ForCausalLM::new(cfg).unwrap();
        // Heterogeneous KV cache shapes & sliding window wired per layer.
        let cache = model.create_cache(32);
        assert_eq!(cache.config().layer_shape(0), (1, 16, 16));
        assert_eq!(cache.config().sliding_window_for(0), Some(8));
        assert_eq!(cache.config().layer_shape(1), (2, 8, 8));
        assert_eq!(cache.config().sliding_window_for(1), None);

        // Experts are exposed in ModuleParameters (and kept frozen).
        let moe_params = model.model.layers[0].mlp.parameters();
        assert!(moe_params.contains_key("experts"));
        assert!(moe_params.contains_key("gate"));

        // Freeze semantics respect actual frozen state.
        let layer = &mut model.model.layers[0];
        assert_eq!(layer.all_frozen(), Some(false));
        assert_eq!(layer.any_frozen(), Some(true)); // frozen experts
        assert!(!layer.trainable_parameters().is_empty());
        layer.freeze_parameters(true);
        assert_eq!(layer.all_frozen(), Some(true));
        assert_eq!(layer.any_frozen(), Some(true));
        assert!(layer.trainable_parameters().is_empty());
    }
}
