//! Muse Glimmer language tower with alternating sliding RoPE and global NoPE attention.
use pmetal_cache::kv_cache::{KVCache, KVCacheConfig};
use pmetal_cache::speculative::SpecCapture;
use pmetal_runtime::compat::{Array, Dtype, Exception, Module, VisitLinears, nn};
use pmetal_runtime::impl_module_params;

use serde::{Deserialize, Serialize};

use crate::checkpointing::checkpointed_layer;
use crate::common::{
    GqaAttnParams, RopeMode, SwiGluMlp, build_gqa_projections, build_lm_head, build_rms_norm,
    gqa_sdpa_with_output, project_lm_head, resolve_causal_mask,
};
use crate::{
    impl_causal_lm_forwards, impl_causal_lm_model, impl_model_config, impl_model_forwards,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MuseGlimmerConfig {
    pub model_type: String,
    pub vocab_size: i32,
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub num_hidden_layers: i32,
    pub num_attention_heads: i32,
    pub num_key_value_heads: i32,
    pub head_dim: i32,
    pub rms_norm_eps: f32,
    pub post_norm_eps: f32,
    pub qk_scale_factor: f32,
    pub sliding_window: i32,
    pub layer_types: Vec<String>,
    pub layer_rope_theta: Vec<f32>,
    pub output_multiplier: f32,
    pub final_logit_softcapping: f32,
    pub max_position_embeddings: i32,
    pub tie_word_embeddings: bool,
    pub hidden_activation: String,
    #[serde(default)]
    pub attention_bias: bool,
}

impl MuseGlimmerConfig {
    pub(crate) fn validate(&self) -> Result<(), Exception> {
        if [
            self.vocab_size,
            self.hidden_size,
            self.intermediate_size,
            self.num_hidden_layers,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            self.sliding_window,
            self.max_position_embeddings,
        ]
        .iter()
        .any(|x| *x <= 0)
            || self.num_attention_heads % self.num_key_value_heads != 0
            || self.head_dim % 2 != 0
            || self
                .num_attention_heads
                .checked_mul(self.head_dim)
                .is_none()
            || self.layer_types.len() != self.num_hidden_layers as usize
            || self.layer_rope_theta.len() != self.layer_types.len()
            || self
                .layer_types
                .iter()
                .any(|t| !matches!(t.as_str(), "sliding_attention" | "full_attention"))
            || self
                .layer_rope_theta
                .iter()
                .any(|t| !t.is_finite() || *t < 0.)
            || [
                self.rms_norm_eps,
                self.post_norm_eps,
                self.qk_scale_factor,
                self.output_multiplier,
                self.final_logit_softcapping,
            ]
            .iter()
            .any(|x| !x.is_finite() || *x <= 0.)
            || self.hidden_activation != "silu"
            || self.attention_bias
        {
            return Err(Exception::custom(
                "Invalid or unsupported Muse Glimmer decoder configuration".to_owned(),
            ));
        }
        Ok(())
    }
}

impl_model_config!(MuseGlimmerConfig {
    num_kv_heads: |s| s.num_key_value_heads,
    head_dim: |s| s.head_dim,
    norm_eps: |s| s.rms_norm_eps,
    rope_theta: |s| s
        .layer_rope_theta
        .iter()
        .copied()
        .find(|v| *v > 0.)
        .unwrap_or(0.),
    tie_word_embeddings: |s| s.tie_word_embeddings,
});

#[derive(Debug, Clone)]
pub struct MuseGlimmerAttention {
    q_proj: nn::Linear,
    k_proj: nn::Linear,
    v_proj: nn::Linear,
    o_proj: nn::Linear,
    gate_proj: nn::Linear,
}
impl_module_params!(MuseGlimmerAttention; q_proj,k_proj,v_proj,o_proj,gate_proj);

#[derive(Debug, Clone)]
pub struct MuseGlimmerDecoderLayer {
    self_attn: MuseGlimmerAttention,
    mlp: SwiGluMlp,
    input_layernorm: nn::RmsNorm,
    post_attention_layernorm: nn::RmsNorm,
    pre_feedforward_layernorm: nn::RmsNorm,
    post_feedforward_layernorm: nn::RmsNorm,
}
impl_module_params!(MuseGlimmerDecoderLayer; self_attn,mlp,input_layernorm,post_attention_layernorm,pre_feedforward_layernorm,post_feedforward_layernorm);

fn centered(x: &Array, norm: &nn::RmsNorm) -> Array {
    x.rms_norm(Some(&norm.weight.as_ref().add_scalar(1.)), norm.eps)
}

impl MuseGlimmerDecoderLayer {
    fn new(c: &MuseGlimmerConfig) -> Result<Self, Exception> {
        let (q_proj, k_proj, v_proj, o_proj) = build_gqa_projections(
            c.hidden_size,
            c.num_attention_heads,
            c.num_key_value_heads,
            c.head_dim,
            false,
            false,
        )?;
        let gate_proj = nn::Linear::new(c.hidden_size, c.num_attention_heads * c.head_dim, false)?;
        let norm = |eps| {
            let mut n = build_rms_norm(c.hidden_size, eps)?;
            n.weight = pmetal_runtime::compat::Param::new(n.weight.as_ref().mul_scalar(0.));
            Ok::<_, Exception>(n)
        };
        Ok(Self {
            self_attn: MuseGlimmerAttention {
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                gate_proj,
            },
            mlp: SwiGluMlp::new(c)?,
            input_layernorm: norm(c.rms_norm_eps)?,
            post_attention_layernorm: norm(c.post_norm_eps)?,
            pre_feedforward_layernorm: norm(c.rms_norm_eps)?,
            post_feedforward_layernorm: norm(c.post_norm_eps)?,
        })
    }

    fn forward(
        &mut self,
        c: &MuseGlimmerConfig,
        i: usize,
        h: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let x = centered(h, &self.input_layernorm);
        let a = &mut self.self_attn;
        let theta = c.layer_rope_theta[i];
        let params = GqaAttnParams {
            n_heads: c.num_attention_heads,
            n_kv_heads: c.num_key_value_heads,
            head_dim: c.head_dim,
            scale: (c.head_dim as f32).sqrt().recip(),
            rope: if theta == 0. {
                RopeMode::None
            } else {
                RopeMode::Plain {
                    dims: c.head_dim,
                    base: theta,
                    scale: 1.,
                    traditional: false,
                }
            },
            sliding_window: (c.layer_types[i] == "sliding_attention").then_some(c.sliding_window),
            logit_softcap: None,
            allow_compressed: false,
            skip_compressed_in_training: true,
            apply_windowed_mask: true,
        };
        let attn = gqa_sdpa_with_output(
            &x,
            &mut a.q_proj,
            &mut a.k_proj,
            &mut a.v_proj,
            params,
            mask,
            cache.map(|kv| (kv, i)),
            positions,
            |q, k| {
                Ok((
                    q.rms_norm(None, c.rms_norm_eps)
                        .mul_scalar(c.qk_scale_factor),
                    k.rms_norm(None, c.rms_norm_eps),
                ))
            },
            |out| {
                let gate = nn::sigmoid(&Module::forward(&mut a.gate_proj, &x)?);
                Module::forward(&mut a.o_proj, &out.multiply(&gate))
            },
        )?;
        let h = h.add(&centered(&attn, &self.post_attention_layernorm));
        let ff = Module::forward(&mut self.mlp, centered(&h, &self.pre_feedforward_layernorm))?;
        Ok(h.add(&centered(&ff, &self.post_feedforward_layernorm)))
    }
}

#[derive(Debug, Clone)]
pub struct MuseGlimmerModel {
    pub config: MuseGlimmerConfig,
    pub embed_tokens: nn::Embedding,
    pub layers: Vec<MuseGlimmerDecoderLayer>,
    pub norm: nn::RmsNorm,
    pub grad_checkpoint: bool,
    pub(crate) stream: Option<crate::dense_stream::DenseStream>,
    pub(crate) stream_vision: bool,
}
impl_module_params!(MuseGlimmerModel; embed_tokens, layers, norm);

impl MuseGlimmerModel {
    /// Create a new MuseGlimmer model.
    pub fn new(config: MuseGlimmerConfig) -> Result<Self, Exception> {
        config.validate()?;
        let embed_tokens = nn::Embedding::new(config.vocab_size, config.hidden_size)?;
        let layers = (0..config.num_hidden_layers)
            .map(|_| MuseGlimmerDecoderLayer::new(&config))
            .collect::<Result<Vec<_>, _>>()?;
        let norm = build_rms_norm(config.hidden_size, config.rms_norm_eps)?;
        Ok(Self {
            config,
            embed_tokens,
            layers,
            norm,
            grad_checkpoint: false,
            stream: None,
            stream_vision: false,
        })
    }

    impl_model_forwards!();

    /// Forward pass with optional DFlash capture.
    pub fn forward_with_capture(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
        positions: Option<&Array>,
        capture: Option<&mut SpecCapture>,
    ) -> Result<Array, Exception> {
        let h = self.embed(input_ids)?;
        self.forward_embeddings(h, mask, cache, positions, capture)
    }

    fn forward_embeddings(
        &mut self,
        mut hidden_states: Array,
        mask: Option<&Array>,
        mut cache: Option<&mut KVCache>,
        positions: Option<&Array>,
        mut capture: Option<&mut SpecCapture>,
    ) -> Result<Array, Exception> {
        let causal_mask =
            resolve_causal_mask(mask.is_some(), cache.is_some(), true, hidden_states.dim(1))?;
        let effective_mask = causal_mask.as_ref().or(mask);

        let c = &self.config;
        let checkpoint_config =
            (self.grad_checkpoint && cache.is_none()).then(|| std::sync::Arc::new(c.clone()));
        let (resident, tail) = if let Some(stream) = &self.stream {
            if self.grad_checkpoint {
                return Err(Exception::custom(
                    "streamed Glimmer requires inference mode",
                ));
            }
            let (resident, tail) = stream.begin(&mut self.layers)?;
            (resident, Some(tail))
        } else {
            (self.layers.as_mut_slice(), None)
        };
        for (i, layer) in resident.iter_mut().enumerate() {
            hidden_states = if let Some(config) = &checkpoint_config {
                let config = config.clone();
                checkpointed_layer(
                    layer,
                    &hidden_states,
                    effective_mask,
                    positions,
                    move |l, x, m, p| l.forward(&config, i, x, m, None, p),
                )?
            } else {
                layer.forward(
                    c,
                    i,
                    &hidden_states,
                    effective_mask,
                    cache.as_deref_mut(),
                    positions,
                )?
            };
            if let Some(buf) = capture.as_deref_mut()
                && buf.wants_hidden_for(i)
            {
                buf.record_hidden(i, hidden_states.clone());
            }
        }
        if let Some(tail) = tail {
            hidden_states = tail.run(hidden_states, cache, capture, |layer, i, h, cache| {
                layer.forward(c, i, h, effective_mask, cache, positions)
            })?;
        }
        Module::forward(&mut self.norm, &hidden_states)
    }

    pub(crate) fn embed(&mut self, ids: &Array) -> Result<Array, Exception> {
        Ok(Module::forward(&mut self.embed_tokens, ids)?.rms_norm(None, self.config.rms_norm_eps))
    }
}

/// MuseGlimmer causal language model.
#[derive(Debug, Clone)]
pub struct MuseGlimmerForCausalLM {
    pub model: MuseGlimmerModel,
    pub lm_head: Option<nn::Linear>,
}
impl_module_params!(MuseGlimmerForCausalLM; model, lm_head);

impl MuseGlimmerForCausalLM {
    /// Create a new MuseGlimmer causal LM.
    pub fn new(config: MuseGlimmerConfig) -> Result<Self, Exception> {
        config.validate()?;
        let lm_head = build_lm_head(
            config.hidden_size,
            config.vocab_size,
            config.tie_word_embeddings,
        )?;
        let model = MuseGlimmerModel::new(config)?;
        Ok(Self { model, lm_head })
    }

    impl_causal_lm_forwards!(lm_head_forward);

    /// Replace patch placeholders with the encoder's normalized features.
    pub fn image_embeddings(
        &mut self,
        ids: &[u32],
        features: &Array,
        token: u32,
    ) -> Result<Array, Exception> {
        if features.ndim() != 2
            || features.dim(1) != self.model.config.hidden_size
            || features.dim(0) == 0
            || ids
                .iter()
                .any(|&id| id != token && id >= self.model.config.vocab_size as u32)
        {
            return Err(Exception::custom(
                "invalid Glimmer image features or prompt IDs",
            ));
        }
        let text_ids: Vec<_> = ids
            .iter()
            .copied()
            .filter(|&id| id != token)
            .map(|id| id as i32)
            .collect();
        if ids.len() - text_ids.len() != features.dim(0) as usize {
            return Err(Exception::custom(
                "Glimmer media placeholder count differs from feature count",
            ));
        }
        // Media rows already carry normalized projections. Skip the embedding
        // lookup and RMS normalization for all of those positions.
        if text_ids.is_empty() {
            // A single lookup determines the activation dtype even for packed weights.
            let dtype = self
                .model
                .embed(&Array::from_i32_slice(&[0]).reshape(&[1, 1]))?
                .dtype_raw();
            return Ok(features
                .as_dtype(dtype)
                .reshape(&[1, features.dim(0), features.dim(1)]));
        }
        let tokens = Array::from_i32_slice(&text_ids).reshape(&[1, -1]);
        let text = self.model.embed(&tokens)?;
        super::inkling2::splice_media_embeddings(&text, ids, features, token)
    }

    /// Prefill a chunk of pre-merged vision and text embeddings.
    pub fn forward_embeddings_last(
        &mut self,
        h: Array,
        cache: &mut KVCache,
    ) -> Result<Array, Exception> {
        if h.ndim() != 3
            || h.dim(0) != 1
            || h.dim(1) == 0
            || h.dim(2) != self.model.config.hidden_size
        {
            return Err(Exception::custom("invalid Glimmer embedding shape"));
        }
        let h = self
            .model
            .forward_embeddings(h, None, Some(cache), None, None)?;
        self.lm_head_forward(&pmetal_runtime::decode::last_token_hidden(&h))
    }

    fn lm_head_forward(&mut self, hidden_states: &Array) -> Result<Array, Exception> {
        let logits = project_lm_head(
            self.lm_head.as_mut(),
            &self.model.embed_tokens,
            hidden_states,
        )?;
        let c = &self.model.config;
        Ok(pmetal_runtime::nn::softcap(
            &logits.mul_scalar(c.output_multiplier),
            c.final_logit_softcapping,
        ))
    }

    /// Forward pass returning normalized decoder hidden states (`[B, L, H]`).
    pub fn forward_hidden(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        self.model.forward_with_cache(input_ids, mask, cache)
    }

    /// Project decoder hidden states to vocabulary logits (`[B, L, V]`).
    pub fn project_logits(&mut self, hidden_states: &Array) -> Result<Array, Exception> {
        self.lm_head_forward(hidden_states)
    }

    /// Create a KV cache for the decoder.
    pub fn create_cache(&self, max_seq_len: usize) -> KVCache {
        KVCache::new(self.cache_config(max_seq_len))
    }

    fn cache_config(&self, max_seq_len: usize) -> KVCacheConfig {
        KVCacheConfig::new(
            self.model.config.num_hidden_layers as usize,
            max_seq_len,
            self.model.config.num_key_value_heads as usize,
            self.model.config.head_dim as usize,
        )
        .with_dtype(self.activation_dtype())
    }

    /// Use the model's local windows for sequential decoding and linear
    /// verification. Keep create_cache for full-prefix sharing.
    pub fn decode_cache_config(&self, max_seq_len: usize) -> KVCacheConfig {
        let c = self.config();
        self.cache_config(max_seq_len).with_layer_windows(|i| {
            (c.layer_types[i] == "sliding_attention").then_some(c.sliding_window as usize)
        })
    }

    /// Get configuration.
    pub fn config(&self) -> &MuseGlimmerConfig {
        &self.model.config
    }

    /// Enable gradient checkpointing for memory-efficient training.
    pub fn enable_gradient_checkpointing(&mut self, _layers_per_block: usize) {
        self.model.grad_checkpoint = true;
    }

    /// Disable gradient checkpointing.
    pub fn disable_gradient_checkpointing(&mut self) {
        self.model.grad_checkpoint = false;
    }
}

impl_causal_lm_model!(MuseGlimmerForCausalLM, MuseGlimmerConfig);

impl MuseGlimmerForCausalLM {
    // MLX promotes the embedding and the first centered norm together.
    // Glimmer 1.5 mixes F16 affine scales with BF16 norms. Its residual
    // stream and attention cache therefore start in F32.
    pub(crate) fn activation_dtype(&self) -> Dtype {
        let embedding = &self.model.embed_tokens;
        let input = embedding
            .quant
            .as_ref()
            .map_or_else(|| embedding.weight.as_ref().dtype(), |q| q.dtype);
        let norm = self.model.layers[0].input_layernorm.weight.as_ref().dtype();
        if norm == input { input } else { Dtype::Float32 }
    }

    fn match_affine_precision(&mut self) {
        if self.activation_dtype() == Dtype::Float32 {
            self.visit_linears_mut("", &mut |_, linear| {
                if let Some(q) = &mut linear.quant
                    && q.params.mode == pmetal_runtime::QuantizedMode::Affine
                    && q.codebook.is_none()
                {
                    q.dtype = Dtype::Float32;
                }
            });
        }
    }

    pub(crate) fn load_weights(
        &mut self,
        dir: &std::path::Path,
        policy: &crate::loader::LoadPolicy,
    ) -> Result<(), crate::loader::LoadError> {
        self.load_text_weights(dir, policy, |_| true)?;
        self.match_affine_precision();
        Ok(())
    }

    pub(crate) fn load_streamed_weights(
        &mut self,
        dir: &std::path::Path,
        policy: &crate::loader::LoadPolicy,
        reader: crate::SafetensorsLayerStreamer,
        resident: usize,
    ) -> Result<(), Exception> {
        let stream = crate::dense_stream::DenseStream::prepare(
            dir,
            reader,
            &mut self.model.layers,
            resident,
            policy,
        )?;
        let tail = self.model.layers.split_off(resident);
        self.load_text_weights(dir, policy, |k| stream.keep(k))
            .map_err(|e| Exception::custom(e.to_string()))?;
        self.model.layers.extend(tail);
        self.match_affine_precision();
        self.model.stream = Some(stream);
        Ok(())
    }

    pub(crate) fn is_text_tensor(k: &str) -> bool {
        ![
            "vision_tower.",
            "vision_adapter.",
            "vision_projection.",
            "model.vision_tower.",
            "model.vision_adapter.",
            "model.vision_projection.",
            "model.multi_modal_projector.",
        ]
        .iter()
        .any(|prefix| k.starts_with(prefix))
    }

    fn load_text_weights(
        &mut self,
        dir: &std::path::Path,
        policy: &crate::loader::LoadPolicy,
        keep: impl Fn(&str) -> bool,
    ) -> Result<(), crate::loader::LoadError> {
        use crate::loader::{LoadError, load_prepared_filtered, packable_paths};
        fn canonical(k: &str) -> String {
            if let Some(rest) = k.strip_prefix("model.language_model.") {
                format!("model.{rest}")
            } else {
                k.strip_prefix("language_model.").unwrap_or(k).to_owned()
            }
        }
        let mut aliases = Vec::new();
        if policy.keep_quantized {
            for path in packable_paths(self) {
                aliases.push(format!("language_model.{path}"));
                if let Some(rest) = path.strip_prefix("model.") {
                    aliases.push(format!("model.language_model.{rest}"));
                }
            }
        }
        load_prepared_filtered(
            self,
            dir,
            policy,
            &aliases,
            |k| keep(k) && Self::is_text_tensor(k),
            |weights, packed| {
                packed.rename(canonical)?;
                let mut mapped = std::collections::HashMap::with_capacity(weights.len());
                for (k, v) in weights {
                    if mapped.insert(canonical(&k), v).is_some() {
                        return Err(LoadError::SafeTensors(format!(
                            "Duplicate Muse Glimmer text tensor {}",
                            canonical(&k)
                        )));
                    }
                }
                Ok(mapped)
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_runtime::compat::ModuleParametersExt;

    fn tiny() -> MuseGlimmerConfig {
        serde_json::from_value(serde_json::json!({
            "model_type":"muse_glimmer_text", "hidden_size":32, "vocab_size":32,
            "num_hidden_layers":2, "num_attention_heads":4, "num_key_value_heads":2,
            "head_dim":8, "intermediate_size":64, "max_position_embeddings":128,
            "layer_types":["sliding_attention","full_attention"], "layer_rope_theta":[500000,0],
            "sliding_window":2, "rms_norm_eps":1e-5,"post_norm_eps":1e-8,
            "qk_scale_factor":3.87, "output_multiplier":0.196116, "final_logit_softcapping":20.,
            "hidden_activation":"silu", "tie_word_embeddings":false
        }))
        .unwrap()
    }

    #[test]
    fn compact_media_embeddings_match_full_prompt_lookup() {
        let mut model = MuseGlimmerForCausalLM::new(tiny()).unwrap();
        let features = Array::from_f32_slice(
            &(0..96).map(|v| v as f32 / 32.).collect::<Vec<_>>(),
            &[3, 32],
        );
        for ids in [
            &[40, 40, 40][..],
            &[1, 40, 40, 2, 40, 3],
            &[40, 1, 2, 40, 40],
        ] {
            let full = Array::from_i32_slice(
                &ids.iter()
                    .map(|&id| if id == 40 { 0 } else { id as i32 })
                    .collect::<Vec<_>>(),
            )
            .reshape(&[1, -1]);
            let text = model.model.embed(&full).unwrap();
            let expected =
                super::super::inkling2::merge_inkling2_image_features(&text, ids, &features, 40)
                    .unwrap();
            let actual = model.image_embeddings(ids, &features, 40).unwrap();
            assert_eq!(actual.shape(), expected.shape());
            assert_eq!(actual.dtype_raw(), expected.dtype_raw());
            assert_eq!(actual.subtract(&expected).abs().max(None).item_f32(), 0.);
        }
        assert!(model.image_embeddings(&[40, 40], &features, 40).is_err());
        assert!(
            model
                .image_embeddings(&[40, 40, 40, 99], &features, 40)
                .is_err()
        );
    }

    #[test]
    #[serial_test::serial]
    fn local_verify_cache_matches_full_history_after_rejection() {
        let mut c = tiny();
        c.sliding_window = 2;
        crate::dispatcher::check_local_verify_cache(crate::DynamicModel::MuseGlimmer(
            MuseGlimmerForCausalLM::new(c).unwrap(),
        ));
    }

    #[test]
    fn invalid_geometry_and_schedules_fail_before_allocation() {
        for bad in [
            MuseGlimmerConfig {
                head_dim: 7,
                ..tiny()
            },
            MuseGlimmerConfig {
                num_key_value_heads: 3,
                ..tiny()
            },
            MuseGlimmerConfig {
                layer_rope_theta: vec![0.],
                ..tiny()
            },
            MuseGlimmerConfig {
                sliding_window: 0,
                ..tiny()
            },
            MuseGlimmerConfig {
                final_logit_softcapping: 0.,
                ..tiny()
            },
        ] {
            assert!(MuseGlimmerForCausalLM::new(bad).is_err());
        }
    }

    #[test]
    fn mixed_affine_checkpoint_keeps_promoted_activations() {
        use pmetal_runtime::{QuantParams, QuantizedMode, compat::Param};
        let mut model = MuseGlimmerForCausalLM::new(MuseGlimmerConfig {
            hidden_size: 64,
            ..tiny()
        })
        .unwrap();
        let embedding = &mut model.model.embed_tokens.weight;
        *embedding = Param::new(embedding.as_ref().as_dtype(Dtype::Float16.as_i32()));
        let layer = &mut model.model.layers[0];
        let norm = &mut layer.input_layernorm.weight;
        *norm = Param::new(norm.as_ref().as_dtype(Dtype::Bfloat16.as_i32()));
        let q = &mut layer.self_attn.q_proj;
        q.weight = Param::new(q.weight.as_ref().as_dtype(Dtype::Float16.as_i32()));
        q.quantize(QuantParams::defaults_for(QuantizedMode::Affine))
            .unwrap();
        model.match_affine_precision();
        let x = model
            .model
            .embed(&Array::from_i32_slice(&[1]).reshape(&[1, 1]))
            .unwrap();
        let layer = &mut model.model.layers[0];
        let normalized = centered(&x, &layer.input_layernorm);
        assert_eq!(normalized.dtype(), Dtype::Float32);
        let projected = Module::forward(&mut layer.self_attn.q_proj, &normalized).unwrap();
        assert_eq!(projected.dtype(), Dtype::Float32);
        assert_eq!(
            layer
                .self_attn
                .q_proj
                .quant
                .as_ref()
                .unwrap()
                .scales
                .dtype(),
            Dtype::Float16
        );
    }

    #[test]
    fn cached_logits_match_across_local_window_boundary() {
        let mut model = MuseGlimmerForCausalLM::new(tiny()).unwrap();
        model.eval().unwrap();
        let tokens = [1, 3, 5, 7, 9, 11];
        let ids = |t: &[i32]| Array::from_i32_slice(t).reshape(&[1, t.len() as i32]);
        let all = model.forward(&ids(&tokens), None).unwrap();
        all.eval();
        let mut cache = KVCache::new(model.decode_cache_config(16));
        let mut start = 0;
        for end in [2, 5, 6] {
            let chunk = model
                .forward_with_cache(&ids(&tokens[start..end]), None, Some(&mut cache))
                .unwrap();
            chunk.eval();
            assert_eq!(chunk.shape(), &[1, (end - start) as i32, 32]);
            for (a, b) in chunk
                .as_slice::<f32>()
                .iter()
                .zip(&all.as_slice::<f32>()[start * 32..end * 32])
            {
                assert!((a - b).abs() < 1e-4, "{a} vs {b} at chunk {start}..{end}");
            }
            assert_eq!(cache.get(0).unwrap().0.dim(2), 2);
            assert_eq!(cache.get(1).unwrap().0.dim(2), end as i32);
            start = end;
        }
    }
}
