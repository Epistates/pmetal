//! Shared pre-norm decoder layer struct and trunk layer-loop runner.
//!
//! [`PreNormDecoderLayer`] holds the exact four standard fields (`self_attn`,
//! `mlp`, `input_layernorm`, `post_attention_layernorm`) so `ModuleParameters`
//! and `VisitLinears` emit byte-identical checkpoint and LoRA parameter paths.
//! [`run_decoder_layers`] centralises the cached/uncached, gradient-checkpointed,
//! and DFlash hidden-state capture loop shared across dense transformer trunks.

use crate::architectures::utils::create_causal_mask;
use crate::checkpointing::checkpointed_layer;
use crate::common::norm::build_rms_norm_pair;
use crate::decoder_layer::{
    AttentionModule, DecoderLayer, MlpModule, NormModule, std_pre_norm_forward,
};
use pmetal_cache::kv_cache::KVCache;
use pmetal_cache::speculative::SpecCapture;
use pmetal_runtime::compat::{
    Array, Embedding, Exception, Linear, ModuleParamMut, ModuleParamRef, ModuleParameters,
    ModuleParametersExt, Parameter, VisitLinears, child_path, nn,
};

/// Standard pre-norm decoder layer:
/// `h = x + self_attn(input_layernorm(x))`, `y = h + mlp(post_attention_layernorm(h))`.
///
/// Re-exported as concrete type aliases (`LlamaDecoderLayer`,
/// `Qwen2DecoderLayer`, `MistralDecoderLayer`, `PhiDecoderLayer`,
/// `GemmaDecoderLayer`) with zero parameter-path or API changes.
#[derive(Debug, Clone)]
pub struct PreNormDecoderLayer<A, M, N = nn::RmsNorm> {
    /// Self-attention layer.
    pub self_attn: A,
    /// MLP layer.
    pub mlp: M,
    /// Input layer norm.
    pub input_layernorm: N,
    /// Post-attention layer norm.
    pub post_attention_layernorm: N,
}

impl<A, M, N> ModuleParameters for PreNormDecoderLayer<A, M, N>
where
    A: Parameter,
    M: Parameter,
    N: Parameter,
{
    fn num_parameters(&self) -> usize {
        Parameter::count_params(&self.self_attn)
            + Parameter::count_params(&self.mlp)
            + Parameter::count_params(&self.input_layernorm)
            + Parameter::count_params(&self.post_attention_layernorm)
    }

    fn parameters(&self) -> ModuleParamRef<'_> {
        let mut out = std::collections::BTreeMap::new();
        Parameter::collect_params(&self.self_attn, "self_attn", &mut out);
        Parameter::collect_params(&self.mlp, "mlp", &mut out);
        Parameter::collect_params(&self.input_layernorm, "input_layernorm", &mut out);
        Parameter::collect_params(
            &self.post_attention_layernorm,
            "post_attention_layernorm",
            &mut out,
        );
        out
    }

    fn trainable_parameters(&self) -> ModuleParamRef<'_> {
        let mut out = std::collections::BTreeMap::new();
        Parameter::collect_trainable_params(&self.self_attn, "self_attn", &mut out);
        Parameter::collect_trainable_params(&self.mlp, "mlp", &mut out);
        Parameter::collect_trainable_params(&self.input_layernorm, "input_layernorm", &mut out);
        Parameter::collect_trainable_params(
            &self.post_attention_layernorm,
            "post_attention_layernorm",
            &mut out,
        );
        out
    }

    fn parameters_mut(&mut self) -> ModuleParamMut<'_> {
        let mut out = std::collections::BTreeMap::new();
        Parameter::collect_params_mut(&mut self.self_attn, "self_attn", &mut out);
        Parameter::collect_params_mut(&mut self.mlp, "mlp", &mut out);
        Parameter::collect_params_mut(&mut self.input_layernorm, "input_layernorm", &mut out);
        Parameter::collect_params_mut(
            &mut self.post_attention_layernorm,
            "post_attention_layernorm",
            &mut out,
        );
        out
    }

    fn freeze_parameters(&mut self, recursive: bool) {
        Parameter::freeze_params(&mut self.self_attn, recursive);
        Parameter::freeze_params(&mut self.mlp, recursive);
        Parameter::freeze_params(&mut self.input_layernorm, recursive);
        Parameter::freeze_params(&mut self.post_attention_layernorm, recursive);
    }

    fn unfreeze_parameters(&mut self, recursive: bool) {
        Parameter::unfreeze_params(&mut self.self_attn, recursive);
        Parameter::unfreeze_params(&mut self.mlp, recursive);
        Parameter::unfreeze_params(&mut self.input_layernorm, recursive);
        Parameter::unfreeze_params(&mut self.post_attention_layernorm, recursive);
    }

    fn all_frozen(&self) -> Option<bool> {
        use pmetal_runtime::compat::combine_all_frozen;
        let a = combine_all_frozen(
            Parameter::all_params_frozen(&self.self_attn),
            Parameter::all_params_frozen(&self.mlp),
        );
        let b = combine_all_frozen(
            Parameter::all_params_frozen(&self.input_layernorm),
            Parameter::all_params_frozen(&self.post_attention_layernorm),
        );
        combine_all_frozen(a, b)
    }

    fn any_frozen(&self) -> Option<bool> {
        use pmetal_runtime::compat::combine_any_frozen;
        let a = combine_any_frozen(
            Parameter::any_param_frozen(&self.self_attn),
            Parameter::any_param_frozen(&self.mlp),
        );
        let b = combine_any_frozen(
            Parameter::any_param_frozen(&self.input_layernorm),
            Parameter::any_param_frozen(&self.post_attention_layernorm),
        );
        combine_any_frozen(a, b)
    }
}

impl<A, M, N> VisitLinears for PreNormDecoderLayer<A, M, N>
where
    A: VisitLinears,
    M: VisitLinears,
    N: VisitLinears,
{
    fn visit_linears_mut(&mut self, prefix: &str, f: &mut dyn FnMut(&str, &mut Linear)) {
        self.self_attn
            .visit_linears_mut(&child_path(prefix, "self_attn"), f);
        self.mlp.visit_linears_mut(&child_path(prefix, "mlp"), f);
        self.input_layernorm
            .visit_linears_mut(&child_path(prefix, "input_layernorm"), f);
        self.post_attention_layernorm
            .visit_linears_mut(&child_path(prefix, "post_attention_layernorm"), f);
    }

    fn visit_embeddings_mut(&mut self, prefix: &str, f: &mut dyn FnMut(&str, &mut Embedding)) {
        self.self_attn
            .visit_embeddings_mut(&child_path(prefix, "self_attn"), f);
        self.mlp.visit_embeddings_mut(&child_path(prefix, "mlp"), f);
        self.input_layernorm
            .visit_embeddings_mut(&child_path(prefix, "input_layernorm"), f);
        self.post_attention_layernorm
            .visit_embeddings_mut(&child_path(prefix, "post_attention_layernorm"), f);
    }

    fn visit_experts_mut(
        &mut self,
        prefix: &str,
        top_k: usize,
        f: &mut dyn FnMut(&str, usize, &mut pmetal_runtime::nn::moe::Linear),
    ) {
        self.self_attn
            .visit_experts_mut(&child_path(prefix, "self_attn"), top_k, f);
        self.mlp
            .visit_experts_mut(&child_path(prefix, "mlp"), top_k, f);
        self.input_layernorm
            .visit_experts_mut(&child_path(prefix, "input_layernorm"), top_k, f);
        self.post_attention_layernorm.visit_experts_mut(
            &child_path(prefix, "post_attention_layernorm"),
            top_k,
            f,
        );
    }
}

impl<A, M, N> PreNormDecoderLayer<A, M, N> {
    /// Construct a pre-norm decoder layer from explicit attention, MLP, and norm modules.
    pub const fn with_norms(
        self_attn: A,
        mlp: M,
        input_layernorm: N,
        post_attention_layernorm: N,
    ) -> Self {
        Self {
            self_attn,
            mlp,
            input_layernorm,
            post_attention_layernorm,
        }
    }
}

impl<A, M> PreNormDecoderLayer<A, M, nn::RmsNorm> {
    /// Construct a standard RMSNorm pre-norm decoder layer from `self_attn`,
    /// `mlp`, `hidden_size`, and `rms_norm_eps`.
    pub fn new_rms_norm(
        self_attn: A,
        mlp: M,
        hidden_size: i32,
        rms_norm_eps: f32,
    ) -> Result<Self, Exception> {
        let (input_layernorm, post_attention_layernorm) =
            build_rms_norm_pair(hidden_size, rms_norm_eps)?;
        Ok(Self::with_norms(
            self_attn,
            mlp,
            input_layernorm,
            post_attention_layernorm,
        ))
    }
}

impl<A, M, N> PreNormDecoderLayer<A, M, N>
where
    A: AttentionModule,
    M: MlpModule,
    N: NormModule,
{
    /// Forward pass without cache.
    pub fn forward(&mut self, x: &Array, mask: Option<&Array>) -> Result<Array, Exception> {
        self.forward_with_cache(x, mask, None, None)
    }

    /// Forward pass with optional KV cache and explicit rotary positions.
    pub fn forward_with_cache(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        std_pre_norm_forward(
            &mut self.input_layernorm,
            &mut self.self_attn,
            &mut self.post_attention_layernorm,
            &mut self.mlp,
            x,
            mask,
            cache,
            positions,
        )
    }
}

impl<A, M, N> DecoderLayer for PreNormDecoderLayer<A, M, N>
where
    A: AttentionModule,
    M: MlpModule,
    N: NormModule,
{
    fn forward_with_cache(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: Option<(&mut KVCache, usize)>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        PreNormDecoderLayer::forward_with_cache(self, x, mask, cache, positions)
    }
}

/// Build an additive causal mask when none was supplied, no KV cache is active,
/// and the architecture requests an explicit causal mask (`allow_default_causal`).
pub fn resolve_causal_mask(
    has_mask: bool,
    has_cache: bool,
    allow_default_causal: bool,
    seq_len: i32,
) -> Result<Option<Array>, Exception> {
    if !has_mask && !has_cache && allow_default_causal {
        Ok(Some(create_causal_mask(seq_len)?))
    } else {
        Ok(None)
    }
}

/// Inject a DeepStack visual feature tensor (`[1, T, hidden]`) into `hidden_states`
/// at positions marked `true` in `media_mask` (`[1, T, 1]`) after `layer_idx`.
#[inline]
pub fn apply_deepstack_if_present(
    hidden_states: Array,
    layer_idx: usize,
    deepstack: Option<(&Array, &[Array])>,
) -> Array {
    if let Some((media_mask, features)) = deepstack
        && let Some(feat) = features.get(layer_idx)
    {
        let added = hidden_states.add(&feat.as_dtype(hidden_states.dtype().as_i32()));
        pmetal_runtime::compat::ops::where_fn(media_mask, &added, &hidden_states)
    } else {
        hidden_states
    }
}

/// Run a slice of [`DecoderLayer`]s sequentially with optional KV caching,
/// gradient checkpointing (when uncached), and speculative hidden-state capture.
#[allow(clippy::too_many_arguments)]
pub fn run_decoder_layers<L>(
    layers: &mut [L],
    hidden_states: Array,
    mask: Option<&Array>,
    cache: Option<&mut KVCache>,
    positions: Option<&Array>,
    grad_checkpoint: bool,
    capture: Option<&mut SpecCapture>,
) -> Result<Array, Exception>
where
    L: DecoderLayer + ModuleParameters + ModuleParametersExt + Clone + Send + 'static,
{
    run_decoder_layers_with_deepstack(
        layers,
        hidden_states,
        mask,
        cache,
        positions,
        grad_checkpoint,
        capture,
        None,
    )
}

/// Variant of [`run_decoder_layers`] supporting per-layer DeepStack feature
/// residual injection (`(media_mask, deepstack_features)`).
#[allow(clippy::too_many_arguments)]
pub fn run_decoder_layers_with_deepstack<L>(
    layers: &mut [L],
    mut hidden_states: Array,
    mask: Option<&Array>,
    cache: Option<&mut KVCache>,
    positions: Option<&Array>,
    grad_checkpoint: bool,
    mut capture: Option<&mut SpecCapture>,
    deepstack: Option<(&Array, &[Array])>,
) -> Result<Array, Exception>
where
    L: DecoderLayer + ModuleParameters + ModuleParametersExt + Clone + Send + 'static,
{
    match cache {
        Some(cache) => {
            for (layer_idx, layer) in layers.iter_mut().enumerate() {
                hidden_states = layer.forward_with_cache(
                    &hidden_states,
                    mask,
                    Some((cache, layer_idx)),
                    positions,
                )?;
                hidden_states = apply_deepstack_if_present(hidden_states, layer_idx, deepstack);
                if let Some(buf) = capture.as_deref_mut()
                    && buf.wants_hidden_for(layer_idx)
                {
                    buf.record_hidden(layer_idx, hidden_states.clone());
                }
            }
        }
        None => {
            for (layer_idx, layer) in layers.iter_mut().enumerate() {
                hidden_states = if grad_checkpoint {
                    checkpointed_layer(
                        layer,
                        &hidden_states,
                        mask,
                        positions,
                        |layer, h, mask, positions| {
                            layer.forward_with_cache(h, mask, None, positions)
                        },
                    )?
                } else {
                    layer.forward_with_cache(&hidden_states, mask, None, positions)?
                };
                hidden_states = apply_deepstack_if_present(hidden_states, layer_idx, deepstack);
                if let Some(buf) = capture.as_deref_mut()
                    && buf.wants_hidden_for(layer_idx)
                {
                    buf.record_hidden(layer_idx, hidden_states.clone());
                }
            }
        }
    }
    Ok(hidden_states)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::{
        GqaAttention, GqaAttentionConfig, SwiGluMlp, build_swiglu_mlp, rotary_embedding,
    };
    use pmetal_runtime::compat::{Dtype, random};
    use pmetal_runtime::rope::RopeConfig;

    #[test]
    #[serial_test::serial]
    fn pre_norm_decoder_layer_builder_preserves_keys_and_forward_parity() {
        random::seed(29);
        let rotary = rotary_embedding("test", 8, RopeConfig::default(), 1.0, false).unwrap();
        let attn = GqaAttentionConfig::new(32, 4, 2, 8).build(rotary).unwrap();
        let mlp = build_swiglu_mlp(32, 64).unwrap();
        let mut layer: PreNormDecoderLayer<GqaAttention, SwiGluMlp> =
            PreNormDecoderLayer::new_rms_norm(attn, mlp, 32, 1e-5).unwrap();

        let keys: Vec<String> = layer
            .flatten_params()
            .keys()
            .map(|k| k.to_string())
            .collect();
        for expected in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ] {
            assert!(
                keys.contains(&expected.to_string()),
                "missing expected parameter key {expected}"
            );
        }

        let x = random::uniform_range(-0.5, 0.5, &[1, 4, 32], Dtype::Float32);
        let out = layer.forward(&x, None).unwrap();

        // Manual pre-norm reference on the same layer weights.
        let normed = layer.input_layernorm.forward(&x);
        let attn_out = layer.self_attn.forward(&normed, None).unwrap();
        let h = x.add(&attn_out);
        let normed2 = layer.post_attention_layernorm.forward(&h);
        let mlp_out = layer.mlp.forward(&normed2).unwrap();
        let expected = h.add(&mlp_out);

        out.eval();
        expected.eval();
        assert_eq!(out.shape(), &[1, 4, 32]);
        let diff = out.subtract(&expected).abs().max(None).item_f32();
        assert!(diff < 1e-5, "PreNormDecoderLayer forward mismatch: {diff}");
    }
}
