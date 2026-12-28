//! DeepSeek-V4 and DeepSeek-V4.1 Flash model architecture.
//!
//! - [`config`][]: [`DeepSeekV4Config`], [`DeepSeekV4LayerKind`], [`DeepSeekV4ScoringFunc`]
//! - [`mhc`][]: Manifold-Constrained Hyper-Connections ([`HyperConnection`],
//!   [`HyperHead`], [`sinkhorn_knopp`])
//! - [`attention`][]: [`DeepSeekV4Attention`] (`sliding_attention`,
//!   `compressed_sparse_attention` / `mla_sparse`,
//!   `heavily_compressed_attention`, `full_attention` / `mla`, shared `K=V`
//!   MQA, cross-layer KV & index sharing)
//! - [`moe`][]: [`DeepSeekV4Router`] & [`DeepSeekV4MoE`] (`sqrtsoftplus`,
//!   `noaux_tc`, `hash_moe` via `tid2eid`, [`crate::common::switch_mlp::SwitchMlp`])
//! - [`engram`][]: [`DeepSeekV4Engram`] multi-order hashed n-gram memory tables
//!   reusing [`pmetal_runtime::ngram_hash_kernel`] and
//!   [`pmetal_runtime::disk_embedding::DiskEmbeddingTable`].

pub mod attention;
pub mod config;
pub mod engram;
pub mod mhc;
pub mod moe;

pub use attention::{AttentionOutputs, DeepSeekV4Attention};
pub use config::{DeepSeekV4Config, DeepSeekV4LayerKind, DeepSeekV4ScoringFunc};
pub use engram::{DeepSeekV4Engram, EngramHash, EngramLayerState, EngramTable};
pub use mhc::{HcCoeffs, HyperConnection, HyperHead, sinkhorn_knopp};
pub use moe::{DeepSeekV4Ffn, DeepSeekV4MoE, DeepSeekV4Router, sqrt_softplus};

use std::collections::HashMap;

use pmetal_cache::kv_cache::{KVCache, KVCacheConfig};
use pmetal_runtime::compat::{Array, Exception, nn, ops};
use pmetal_runtime::impl_module_params;

use crate::common::switch_mlp::SwitchMlp;
use crate::common::{
    build_lm_head, build_rms_norm, placeholder_embedding, placeholder_rms_norm, project_lm_head,
};
use crate::impl_causal_lm_model;
use crate::loader::experts::stack_experts;

/// Per-request streaming state for all Engram layers (kept out of `self`).
#[derive(Debug, Clone, Default)]
pub struct EngramCache {
    pub states: Vec<Option<EngramLayerState>>,
}

impl EngramCache {
    pub fn new(num_layers: usize) -> Self {
        Self {
            states: vec![None; num_layers],
        }
    }

    pub fn layer_mut(&mut self, layer_idx: usize) -> &mut EngramLayerState {
        if self.states.len() <= layer_idx {
            self.states.resize(layer_idx + 1, None);
        }
        self.states[layer_idx].get_or_insert_with(EngramLayerState::default)
    }
}

/// One DeepSeek-V4 / V4.1 decoder layer supporting optional mHC residual
/// expansion and optional Engram conditional memory injection.
#[derive(Debug, Clone)]
pub struct DeepSeekV4DecoderLayer {
    pub layer_id: usize,
    pub input_layernorm: nn::RmsNorm,
    pub hc_attn: Option<HyperConnection>,
    pub self_attn: DeepSeekV4Attention,
    pub engram: Option<std::sync::Arc<std::sync::Mutex<()>>>,
    pub post_attention_layernorm: nn::RmsNorm,
    pub hc_mlp: Option<HyperConnection>,
    pub mlp: DeepSeekV4Ffn,
}

// Note: `DeepSeekV4Engram` holds `Option<Arc<DiskEmbeddingTable>>` and is not
// `Clone`; keeping Engram modules in a separate vector on `DeepSeekV4Model`
// lets `DeepSeekV4DecoderLayer` remain `Clone` cleanly.
impl_module_params!(
    DeepSeekV4DecoderLayer;
    input_layernorm, hc_attn, self_attn, post_attention_layernorm, hc_mlp, mlp
);

impl DeepSeekV4DecoderLayer {
    pub fn new(config: &DeepSeekV4Config, layer_id: usize) -> Result<Self, Exception> {
        let use_hc = config.hc_mult > 1;
        Ok(Self {
            layer_id,
            input_layernorm: build_rms_norm(config.hidden_size, config.rms_norm_eps)?,
            hc_attn: use_hc
                .then(|| {
                    HyperConnection::new(
                        config.hidden_size,
                        config.hc_mult,
                        config.hc_sinkhorn_iters,
                        config.hc_eps,
                    )
                })
                .transpose()?,
            self_attn: DeepSeekV4Attention::new(config, layer_id)?,
            engram: None,
            post_attention_layernorm: build_rms_norm(config.hidden_size, config.rms_norm_eps)?,
            hc_mlp: use_hc
                .then(|| {
                    HyperConnection::new(
                        config.hidden_size,
                        config.hc_mult,
                        config.hc_sinkhorn_iters,
                        config.hc_eps,
                    )
                })
                .transpose()?,
            mlp: DeepSeekV4Ffn::new(config, layer_id)?,
        })
    }

    pub fn new_for_loading(config: &DeepSeekV4Config, layer_id: usize) -> Result<Self, Exception> {
        let use_hc = config.hc_mult > 1;
        Ok(Self {
            layer_id,
            input_layernorm: placeholder_rms_norm(config.rms_norm_eps),
            hc_attn: use_hc.then(|| {
                HyperConnection::new_for_loading(
                    config.hidden_size,
                    config.hc_mult,
                    config.hc_sinkhorn_iters,
                    config.hc_eps,
                )
            }),
            self_attn: DeepSeekV4Attention::new_for_loading(config, layer_id)?,
            engram: None,
            post_attention_layernorm: placeholder_rms_norm(config.rms_norm_eps),
            hc_mlp: use_hc.then(|| {
                HyperConnection::new_for_loading(
                    config.hidden_size,
                    config.hc_mult,
                    config.hc_sinkhorn_iters,
                    config.hc_eps,
                )
            }),
            mlp: DeepSeekV4Ffn::new_for_loading(config, layer_id),
        })
    }

    /// Execute one decoder layer on either single-stream `[B, S, D]` or mHC
    /// multi-stream `[B, S, M, D]` activations.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        hidden: &Array,
        token_ids: Option<&Array>,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
        positions: Option<&Array>,
        shared_kv: Option<(&Array, &Array)>,
        shared_sparse_mask: Option<&Array>,
        engram: Option<(&DeepSeekV4Engram, Option<&mut EngramLayerState>)>,
    ) -> Result<AttentionOutputs, Exception> {
        let (mut streams, attn_out) = if let Some(ref hc) = self.hc_attn {
            let (branch_in, coeffs) = hc.mix_pre(hidden)?;
            let normed = self.input_layernorm.forward(&branch_in);
            let attn = self.self_attn.forward(
                &normed,
                mask,
                cache,
                positions,
                shared_kv,
                shared_sparse_mask,
            )?;
            let next = hc.mix_post(hidden, &attn.hidden, &coeffs);
            (next, attn)
        } else {
            let normed = self.input_layernorm.forward(hidden);
            let attn = self.self_attn.forward(
                &normed,
                mask,
                cache,
                positions,
                shared_kv,
                shared_sparse_mask,
            )?;
            (hidden.add(&attn.hidden), attn)
        };

        // Optional Engram conditional memory residual injection (when token_ids available).
        if let (Some((eng, eng_state)), Some(ids)) = (engram, token_ids) {
            let delta = eng.forward(&streams, ids, eng_state)?;
            streams = streams.add(&delta);
        }

        let out_streams = if let Some(ref hc) = self.hc_mlp {
            let (branch_in, coeffs) = hc.mix_pre(&streams)?;
            let normed = self.post_attention_layernorm.forward(&branch_in);
            let mlp_out = self.mlp.forward(&normed, token_ids)?;
            hc.mix_post(&streams, &mlp_out, &coeffs)
        } else {
            let normed = self.post_attention_layernorm.forward(&streams);
            let mlp_out = self.mlp.forward(&normed, token_ids)?;
            streams.add(&mlp_out)
        };

        Ok(AttentionOutputs {
            hidden: out_streams,
            produced_kv: attn_out.produced_kv,
            produced_sparse_mask: attn_out.produced_sparse_mask,
        })
    }
}

/// Multi-Token Prediction (MTP) lookahead module matching `DeepSeekMTPModule`.
#[derive(Debug, Clone)]
pub struct DeepSeekV4MTPModule {
    pub eh_proj: nn::Linear,
    pub enorm: nn::RmsNorm,
    pub hnorm: nn::RmsNorm,
    pub layer: DeepSeekV4DecoderLayer,
}
impl_module_params!(DeepSeekV4MTPModule; eh_proj, enorm, hnorm, layer);

impl DeepSeekV4MTPModule {
    pub fn new(config: &DeepSeekV4Config, layer_idx: usize) -> Result<Self, Exception> {
        let hidden = config.hidden_size;
        Ok(Self {
            eh_proj: nn::LinearBuilder::new(hidden * 2, hidden)
                .bias(false)
                .build()?,
            enorm: build_rms_norm(hidden, config.rms_norm_eps)?,
            hnorm: build_rms_norm(hidden, config.rms_norm_eps)?,
            layer: DeepSeekV4DecoderLayer::new(config, layer_idx)?,
        })
    }

    pub fn new_for_loading(config: &DeepSeekV4Config, layer_idx: usize) -> Result<Self, Exception> {
        Ok(Self {
            eh_proj: nn::Linear::placeholder(),
            enorm: placeholder_rms_norm(config.rms_norm_eps),
            hnorm: placeholder_rms_norm(config.rms_norm_eps),
            layer: DeepSeekV4DecoderLayer::new_for_loading(config, layer_idx)?,
        })
    }

    pub fn forward(
        &mut self,
        h_prev: &Array,
        e_curr: &Array,
        mask: Option<&Array>,
        token_ids: Option<&Array>,
    ) -> Result<Array, Exception> {
        let hn = self.hnorm.forward(h_prev);
        let en = self.enorm.forward(e_curr);
        let combined = ops::concatenate_axis(&[&hn, &en], -1);
        let mut x = self.eh_proj.forward(&combined);
        let hc_mult = self.layer.hc_attn.as_ref().map_or(1, |hc| hc.hc_mult);
        if hc_mult > 1 {
            let b = x.dim(0);
            let s = x.dim(1);
            let d = x.dim(2);
            x = ops::broadcast_to(&x.expand_dims(-2), &[b, s, hc_mult, d]);
        }
        let out = self
            .layer
            .forward(&x, token_ids, mask, None, None, None, None, None)?;
        if hc_mult > 1 {
            Ok(out.hidden.mean_axis(-2, false))
        } else {
            Ok(out.hidden)
        }
    }
}

/// Base DeepSeek-V4 / V4.1 transformer trunk.
#[derive(Debug)]
pub struct DeepSeekV4Model {
    pub config: DeepSeekV4Config,
    pub embed_tokens: nn::Embedding,
    pub layers: Vec<DeepSeekV4DecoderLayer>,
    /// Per-layer optional Engram modules (`len == num_hidden_layers`).
    pub engrams: Vec<Option<DeepSeekV4Engram>>,
    pub hc_head: Option<HyperHead>,
    pub norm: nn::RmsNorm,
    pub grad_checkpoint: bool,
}
impl_module_params!(DeepSeekV4Model; embed_tokens, layers, engrams, hc_head, norm);

impl DeepSeekV4Model {
    pub fn new(config: DeepSeekV4Config) -> Result<Self, Exception> {
        config.validate()?;
        let n_layers = config.num_hidden_layers as usize;
        let embed_tokens = nn::Embedding::new(config.vocab_size, config.hidden_size)?;
        let layers = (0..n_layers)
            .map(|i| DeepSeekV4DecoderLayer::new(&config, i))
            .collect::<Result<Vec<_>, _>>()?;
        let engrams = (0..n_layers)
            .map(|i| {
                config
                    .engram_index_of(i)
                    .map(|eng_idx| DeepSeekV4Engram::new(&config, eng_idx, true))
                    .transpose()
            })
            .collect::<Result<Vec<_>, _>>()?;
        let hc_head = (config.hc_mult > 1)
            .then(|| HyperHead::new(config.hidden_size, config.hc_mult, config.rms_norm_eps))
            .transpose()?;
        let norm = build_rms_norm(config.hidden_size, config.rms_norm_eps)?;
        Ok(Self {
            config,
            embed_tokens,
            layers,
            engrams,
            hc_head,
            norm,
            grad_checkpoint: false,
        })
    }

    pub fn new_for_loading(config: DeepSeekV4Config) -> Result<Self, Exception> {
        config.validate()?;
        let n_layers = config.num_hidden_layers as usize;
        let embed_tokens = placeholder_embedding();
        let layers = (0..n_layers)
            .map(|i| DeepSeekV4DecoderLayer::new_for_loading(&config, i))
            .collect::<Result<Vec<_>, _>>()?;
        let engrams = (0..n_layers)
            .map(|i| {
                config
                    .engram_index_of(i)
                    .map(|eng_idx| DeepSeekV4Engram::new_for_loading(&config, eng_idx))
            })
            .collect();
        let hc_head = (config.hc_mult > 1).then(|| {
            HyperHead::new_for_loading(config.hidden_size, config.hc_mult, config.rms_norm_eps)
        });
        let norm = placeholder_rms_norm(config.rms_norm_eps);
        Ok(Self {
            config,
            embed_tokens,
            layers,
            engrams,
            hc_head,
            norm,
            grad_checkpoint: false,
        })
    }

    pub fn forward(&mut self, input_ids: &Array, mask: Option<&Array>) -> Result<Array, Exception> {
        self.forward_with_caches(input_ids, mask, None)
    }

    pub fn forward_with_caches(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        self.forward_with_engram_caches(input_ids, mask, cache, None)
    }

    pub fn forward_with_engram_caches(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
        engram_cache: Option<&mut EngramCache>,
    ) -> Result<Array, Exception> {
        let embeddings = self.embed_tokens.forward(input_ids);
        self.run_embeddings(
            &embeddings,
            Some(input_ids),
            mask,
            cache,
            engram_cache,
            None,
        )
    }

    pub fn forward_embeddings_with_caches(
        &mut self,
        embeddings: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        self.run_embeddings(embeddings, None, mask, cache, None, positions)
    }

    fn run_embeddings(
        &mut self,
        embeddings: &Array,
        token_ids: Option<&Array>,
        mask: Option<&Array>,
        mut cache: Option<&mut KVCache>,
        mut engram_cache: Option<&mut EngramCache>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let n_layers = self.layers.len();
        let mut h = if self.config.hc_mult > 1 {
            let b = embeddings.dim(0);
            let s = embeddings.dim(1);
            let d = embeddings.dim(2);
            ops::broadcast_to(&embeddings.expand_dims(-2), &[b, s, self.config.hc_mult, d])
        } else {
            embeddings.clone()
        };

        // Keep donor KV and sparse masks in-memory for uncached prefill and
        // for zero-overhead index sharing across follower layers.
        let mut local_kv: Vec<Option<(Array, Array)>> = vec![None; n_layers];
        let mut local_masks: Vec<Option<Array>> = vec![None; n_layers];

        for i in 0..n_layers {
            let donor = self.layers[i].self_attn.kv_shared_source_layer;
            let shared_kv_owned = donor.and_then(|d| {
                if cache.is_some() {
                    None
                } else {
                    local_kv[d].as_ref()
                }
            });
            let shared_mask_owned = donor.and_then(|d| local_masks[d].as_ref());
            let eng_ref = self.engrams[i].as_ref().map(|eng| {
                let st = engram_cache.as_deref_mut().map(|ec| ec.layer_mut(i));
                (eng, st)
            });

            let out = self.layers[i].forward(
                &h,
                token_ids,
                mask,
                cache.as_deref_mut(),
                positions,
                shared_kv_owned.map(|(k, v)| (k, v)),
                shared_mask_owned,
                eng_ref,
            )?;
            h = out.hidden;
            if donor.is_none() {
                if cache.is_none() {
                    local_kv[i] = out.produced_kv;
                }
                local_masks[i] = out.produced_sparse_mask;
            }
        }

        let collapsed = if let Some(ref head) = self.hc_head {
            head.forward(&h)?
        } else {
            h
        };
        Ok(self.norm.forward(&collapsed))
    }
}

/// Full DeepSeek-V4 / DeepSeek-V4.1 Flash causal language model.
#[derive(Debug)]
pub struct DeepSeekV4ForCausalLM {
    pub model: DeepSeekV4Model,
    pub lm_head: Option<nn::Linear>,
    pub mtp_modules: Vec<DeepSeekV4MTPModule>,
}
impl_module_params!(DeepSeekV4ForCausalLM; model, lm_head, mtp_modules);

impl DeepSeekV4ForCausalLM {
    pub fn new(config: DeepSeekV4Config) -> Result<Self, Exception> {
        let lm_head = build_lm_head(
            config.hidden_size,
            config.vocab_size,
            config.tie_word_embeddings,
        )?;
        let mut mtp_modules = Vec::new();
        if config.use_mtp && config.num_nextn_predict_layers > 0 {
            let base = config.num_hidden_layers.max(0) as usize;
            for i in 0..config.num_nextn_predict_layers as usize {
                mtp_modules.push(DeepSeekV4MTPModule::new(&config, base + i)?);
            }
        }
        let model = DeepSeekV4Model::new(config)?;
        Ok(Self {
            model,
            lm_head,
            mtp_modules,
        })
    }

    pub fn new_for_loading(config: DeepSeekV4Config) -> Result<Self, Exception> {
        let lm_head = (!config.tie_word_embeddings).then(nn::Linear::placeholder);
        let mut mtp_modules = Vec::new();
        if config.use_mtp && config.num_nextn_predict_layers > 0 {
            let base = config.num_hidden_layers.max(0) as usize;
            for i in 0..config.num_nextn_predict_layers as usize {
                mtp_modules.push(DeepSeekV4MTPModule::new_for_loading(&config, base + i)?);
            }
        }
        let model = DeepSeekV4Model::new_for_loading(config)?;
        Ok(Self {
            model,
            lm_head,
            mtp_modules,
        })
    }

    fn lm_head_forward(&mut self, hidden: &Array) -> Result<Array, Exception> {
        project_lm_head(self.lm_head.as_mut(), &self.model.embed_tokens, hidden)
    }

    pub fn forward(&mut self, input_ids: &Array, mask: Option<&Array>) -> Result<Array, Exception> {
        self.forward_with_caches(input_ids, mask, None)
    }

    pub fn forward_with_caches(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        let hidden = self.model.forward_with_caches(input_ids, mask, cache)?;
        self.lm_head_forward(&hidden)
    }

    pub fn forward_with_engram_caches(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
        engram_cache: Option<&mut EngramCache>,
    ) -> Result<Array, Exception> {
        let hidden = self
            .model
            .forward_with_engram_caches(input_ids, mask, cache, engram_cache)?;
        self.lm_head_forward(&hidden)
    }

    pub fn forward_embeddings_with_caches(
        &mut self,
        embeddings: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let hidden = self
            .model
            .forward_embeddings_with_caches(embeddings, mask, cache, positions)?;
        self.lm_head_forward(&hidden)
    }

    /// Build a heterogeneous [`KVCache`] matching each layer's layout:
    /// - Shared-KV consumer layers receive `(0, 0, 0)` (no duplicate slot).
    /// - MLA layers receive `(1, qk_rope_head_dim, kv_lora_rank)`.
    /// - Shared `K=V` MQA layers receive `(1, q_head_dim, q_head_dim)`.
    /// - Standard GQA layers receive `(n_kv_heads, q_head_dim, v_head_dim)`.
    /// - Layers owning a `DeepseekSparseIndexer` receive an indexer slot at
    ///   `num_layers + layer_id` with shape `(1, index_head_dim, 1)`.
    pub fn create_cache(&self, max_seq_len: usize) -> KVCache {
        let n = self.model.layers.len();
        let has_any_indexer = self
            .model
            .layers
            .iter()
            .any(|l| l.self_attn.indexer.is_some());
        let total_slots = if has_any_indexer { 2 * n } else { n };

        let shapes: Vec<(usize, usize, usize)> = (0..total_slots)
            .map(|slot| {
                if slot < n {
                    let attn = &self.model.layers[slot].self_attn;
                    if attn.kv_shared_source_layer.is_some() {
                        (0, 0, 0)
                    } else if attn.use_mla {
                        (
                            1,
                            attn.qk_rope_head_dim.max(0) as usize,
                            attn.kv_lora_rank.max(1) as usize,
                        )
                    } else if attn.shared_kv_mqa {
                        (1, attn.q_head_dim as usize, attn.q_head_dim as usize)
                    } else {
                        (
                            attn.n_kv_heads as usize,
                            attn.q_head_dim as usize,
                            attn.v_head_dim as usize,
                        )
                    }
                } else {
                    let layer_id = slot - n;
                    if let Some(ref idx) = self.model.layers[layer_id].self_attn.indexer {
                        (1, idx.head_dim as usize, 1)
                    } else {
                        (0, 0, 0)
                    }
                }
            })
            .collect();

        let default_h = shapes.first().map_or(1, |s| s.0.max(1));
        let default_k = shapes.first().map_or(1, |s| s.1.max(1));
        let default_v = shapes.first().map_or(1, |s| s.2.max(1));

        let cfg = KVCacheConfig::new(total_slots, max_seq_len, default_h, default_k)
            .with_value_head_dim(default_v)
            .with_layer_shapes(move |slot| shapes[slot]);
        KVCache::new(cfg)
    }

    pub fn config(&self) -> &DeepSeekV4Config {
        &self.model.config
    }

    pub fn use_placeholder_experts(&mut self) {
        for layer in &mut self.model.layers {
            if let DeepSeekV4Ffn::MoE(block) = &mut layer.mlp {
                block.switch_mlp = SwitchMlp::new_placeholder(block.gate.top_k as usize);
            }
        }
    }
}

crate::impl_moe_offloadable!(
    DeepSeekV4ForCausalLM,
    requires: |this| this
        .model
        .layers
        .iter()
        .any(|l| matches!(&l.mlp, DeepSeekV4Ffn::MoE(b) if b.switch_mlp.is_placeholder())),
    offloaded: |this| this.model.layers.iter().find_map(|l| match &l.mlp {
        DeepSeekV4Ffn::MoE(b) => b.switch_mlp.offloaded_experts(),
        DeepSeekV4Ffn::Dense(_) => None,
    }),
    attach: |this, experts_dir, options| {
        let expected = this.model.config.n_routed_experts.unwrap_or(0) as usize;
        crate::common::switch_mlp::attach_switch_mlp_offload_with_options(
            experts_dir,
            options,
            expected,
            this.model
                .layers
                .iter_mut()
                .enumerate()
                .filter_map(|(i, l)| match &mut l.mlp {
                    DeepSeekV4Ffn::MoE(b) => Some((i, &mut b.switch_mlp)),
                    DeepSeekV4Ffn::Dense(_) => None,
                }),
        )
    },
);

impl_causal_lm_model!(DeepSeekV4ForCausalLM, DeepSeekV4Config);

/// Canonicalize DeepSeek-V4 / V4.1 checkpoint tensor names before assignment.
pub fn canonicalize_deepseek_v4_key(key: &str) -> String {
    key.replace(".self_attn.q_idx_proj.", ".self_attn.indexer.wq_b.")
        .replace(".self_attn.k_idx_proj.", ".self_attn.indexer.wk.")
        .replace(".self_attn.k_idx_norm.", ".self_attn.indexer.k_norm.")
        .replace(
            ".self_attn.idx_weights_proj.",
            ".self_attn.indexer.weights_proj.",
        )
        .replace(".engram.embeddings.", ".engram.ngram_embedding.")
        .replace(".hyper_head.", ".hc_head.")
}

/// Sanitize a DeepSeek-V4 / V4.1 checkpoint map (alias remapping + routed
/// expert stacking into `mlp.switch_mlp.{gate,up,down}_proj.weight`).
pub fn sanitize_weights(
    weights: HashMap<String, Array>,
) -> Result<HashMap<String, Array>, Exception> {
    let remapped: HashMap<String, Array> = weights
        .into_iter()
        .map(|(k, v)| (canonicalize_deepseek_v4_key(&k), v))
        .collect();
    stack_experts("deepseek_v4", remapped)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_runtime::compat::{Dtype, ModuleParametersExt, random};
    use serial_test::serial;

    fn tiny_v4_config() -> DeepSeekV4Config {
        DeepSeekV4Config {
            model_type: "deepseek_v4".to_string(),
            vocab_size: 64,
            hidden_size: 16,
            intermediate_size: 32,
            moe_intermediate_size: 16,
            num_hidden_layers: 4,
            num_attention_heads: 4,
            num_key_value_heads: Some(1),
            head_dim: Some(8),
            shared_kv_mqa: true,
            use_mla: false,
            qk_nope_head_dim: 4,
            qk_rope_head_dim: 4,
            v_head_dim: 8,
            layer_types: vec![
                "sliding_attention".to_string(),
                "compressed_sparse_attention".to_string(),
                "heavily_compressed_attention".to_string(),
                "full_attention".to_string(),
            ],
            pool_size: 2,
            heavy_pool_size: 4,
            sliding_window: Some(3),
            index_topk: Some(4),
            index_n_heads: Some(2),
            index_head_dim: Some(4),
            hc_mult: 4,
            hc_sinkhorn_iters: 20,
            hc_eps: 1e-6,
            n_routed_experts: Some(4),
            n_shared_experts: Some(1),
            num_experts_per_tok: 2,
            scoring_func: DeepSeekV4ScoringFunc::Sigmoid,
            topk_method: pmetal_native_models::deepseek_native::TopkMethod::NoauxTc,
            first_k_dense_replace: 1,
            tie_word_embeddings: true,
            ..DeepSeekV4Config::default()
        }
    }

    fn tiny_v41_flash_config() -> DeepSeekV4Config {
        DeepSeekV4Config {
            model_type: "deepseek_v41".to_string(),
            vocab_size: 64,
            hidden_size: 16,
            intermediate_size: 32,
            moe_intermediate_size: 16,
            num_hidden_layers: 4,
            num_attention_heads: 4,
            num_key_value_heads: Some(1),
            use_mla: true,
            shared_kv_mqa: false,
            kv_lora_rank: 8,
            q_lora_rank: Some(8),
            o_lora_rank: Some(8),
            qk_nope_head_dim: 4,
            qk_rope_head_dim: 4,
            v_head_dim: 4,
            layer_types: vec![
                "mla_sparse".to_string(),
                "mla".to_string(),
                "mla_sparse".to_string(),
                "mla".to_string(),
            ],
            index_topk: Some(3),
            index_n_heads: Some(2),
            index_head_dim: Some(4),
            kv_shared_source_layers: Some(vec![None, None, Some(0), Some(1)]),
            share_index_with_kv: true,
            hc_mult: 4,
            hc_sinkhorn_iters: 20,
            hc_eps: 1e-6,
            n_routed_experts: Some(4),
            n_shared_experts: Some(1),
            num_experts_per_tok: 2,
            scoring_func: DeepSeekV4ScoringFunc::Sqrtsoftplus,
            topk_method: pmetal_native_models::deepseek_native::TopkMethod::NoauxTc,
            first_k_dense_replace: 0,
            use_hash_moe: true,
            hash_moe_layers: vec![0],
            engram_layers: vec![1],
            engram_ngram_size: 3,
            engram_heads_per_ngram: 2,
            engram_embed_dim: Some(16),
            engram_vocab_size_base: 32,
            engram_vocab_size_divisible_by: 8,
            engram_conv_kernel_size: 2,
            engram_seed: 42,
            eos_token_id: Some(serde_json::json!(2)),
            use_mtp: true,
            num_nextn_predict_layers: 1,
            tie_word_embeddings: false,
            ..DeepSeekV4Config::default()
        }
    }

    fn max_abs_diff(a: &Array, b: &Array) -> f32 {
        a.eval();
        b.eval();
        a.as_dtype(Dtype::Float32.as_i32())
            .subtract(&b.as_dtype(Dtype::Float32.as_i32()))
            .abs()
            .max(None)
            .item_f32()
    }

    #[test]
    fn config_nested_text_and_rope_params_and_validation() {
        let json = r#"{
            "model_type": "deepseek_v41",
            "text_config": {
                "vocab_size": 128,
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "use_mla": true,
                "kv_lora_rank": 16,
                "qk_nope_head_dim": 4,
                "qk_rope_head_dim": 4,
                "v_head_dim": 4,
                "num_kv_shared_layers": 2,
                "scoring_func": "sqrtsoftplus",
                "layer_types": ["mla_sparse", "mla", "mla_sparse", "mla"],
                "rope_parameters": {
                    "rope_type": "linear",
                    "factor": 2.0,
                    "rope_theta": 50000.0
                }
            }
        }"#;
        let cfg = DeepSeekV4Config::from_config_json(json).unwrap();
        assert_eq!(cfg.rope_theta, 50_000.0);
        assert_eq!(cfg.scoring_func, DeepSeekV4ScoringFunc::Sqrtsoftplus);
        assert_eq!(cfg.kv_shared_source_layer(0), None);
        assert_eq!(cfg.kv_shared_source_layer(2), Some(0));
        assert_eq!(cfg.kv_shared_source_layer(3), Some(1));

        let mut bad = cfg.clone();
        bad.kv_shared_source_layers = Some(vec![None, Some(2), None, None]);
        assert!(bad.validate().is_err());

        let mut bad_hc = cfg;
        bad_hc.hc_mult = 0;
        assert!(bad_hc.validate().is_err());
    }

    #[test]
    #[serial]
    fn sinkhorn_knopp_is_doubly_stochastic_for_normal_and_extreme_logits() {
        random::seed(7);
        for (scale, iters, row_tol) in [
            (1.0f32, 20usize, 1e-4f32),
            (5.0, 250, 1e-3),
            (25.0, 250, 1e-2),
            (50.0, 250, 1e-2),
        ] {
            let logits = random::uniform_range(-scale, scale, &[2, 5, 4, 4], Dtype::Float32);
            let p = sinkhorn_knopp(&logits, iters, 1e-6);
            p.eval();
            assert_eq!(p.shape(), &[2, 5, 4, 4]);
            let min_val = p.min(None).item_f32();
            assert!(min_val >= 0.0, "negative entry {min_val} at scale {scale}");
            let ones = Array::ones_f32(&[2, 5, 4]);
            let row_err = max_abs_diff(&p.sum_axis(-1, false), &ones);
            let col_err = max_abs_diff(&p.sum_axis(-2, false), &ones);
            assert!(
                row_err < row_tol,
                "row sum err {row_err} >= {row_tol} at scale {scale} iters {iters}"
            );
            assert!(
                col_err < 1e-4,
                "col sum err {col_err} at scale {scale} iters {iters}"
            );
        }
        // Extreme logits stay finite, non-negative, and column-normalized at default 20 iterations,
        // and converge monotonically as iterations increase.
        let extreme = random::uniform_range(-50.0, 50.0, &[2, 3, 4, 4], Dtype::Float32);
        let p_20 = sinkhorn_knopp(&extreme, 20, 1e-6);
        let p_250 = sinkhorn_knopp(&extreme, 250, 1e-6);
        p_20.eval();
        p_250.eval();
        assert!(
            p_20.as_slice::<f32>()
                .iter()
                .all(|v| v.is_finite() && *v >= 0.0)
        );
        let ones_ext = Array::ones_f32(&[2, 3, 4]);
        let r20 = max_abs_diff(&p_20.sum_axis(-1, false), &ones_ext);
        let r250 = max_abs_diff(&p_250.sum_axis(-1, false), &ones_ext);
        assert!(max_abs_diff(&p_20.sum_axis(-2, false), &ones_ext) < 1e-4);
        assert!(r250 <= r20, "expected convergence: r250={r250} > r20={r20}");

        let mut hc = HyperConnection::new(16, 4, 20, 1e-6).unwrap();
        let head = HyperHead::new(16, 4, 1e-6).unwrap();
        let streams = random::uniform_range(-0.5, 0.5, &[2, 3, 4, 16], Dtype::Float32);
        let (branch_in, coeffs) = hc.mix_pre(&streams).unwrap();
        assert_eq!(branch_in.shape(), &[2, 3, 16]);
        let ones = Array::ones_f32(&[2, 3, 4]);
        assert!(max_abs_diff(&coeffs.h_res.sum_axis(-1, false), &ones) < 1e-4);
        assert!(max_abs_diff(&coeffs.h_res.sum_axis(-2, false), &ones) < 1e-4);
        let updated = hc.mix_post(&streams, &branch_in, &coeffs);
        assert_eq!(updated.shape(), &[2, 3, 4, 16]);
        let collapsed = head.forward(&updated).unwrap();
        assert_eq!(collapsed.shape(), &[2, 3, 16]);
        let _ = &mut hc;
    }

    #[test]
    #[serial]
    fn sqrtsoftplus_stability_and_hash_moe_determinism() {
        let extreme = Array::from_f32_slice(&[-100.0, -20.0, 0.0, 20.0, 100.0], &[5]);
        let out = sqrt_softplus(&extreme);
        out.eval();
        let vals = out.as_slice::<f32>();
        for &v in vals {
            assert!(
                v.is_finite() && v >= 0.0,
                "unstable sqrtsoftplus value: {v}"
            );
        }
        assert!(vals[0] < 1e-6);
        assert!((vals[2] - 2.0f32.ln().sqrt()).abs() < 1e-5);
        assert!((vals[4] - 10.0).abs() < 1e-4);

        // Verify noaux_tc bias affects expert selection without changing weight normalization.
        let mut cfg = tiny_v41_flash_config();
        cfg.norm_topk_prob = true;
        cfg.routed_scaling_factor = 2.0;
        let mut router = DeepSeekV4Router::new(&cfg, 1).unwrap();
        router.e_score_correction_bias =
            pmetal_runtime::compat::Buffer(Array::from_f32_slice(&[0.0, 0.0, 100.0, 100.0], &[4]));
        let h = Array::zeros_f32(&[3, 16]);
        let (inds, weights) = router.forward(&h, None).unwrap();
        inds.eval();
        weights.eval();
        for &e in inds.as_slice::<i32>() {
            assert!(e == 2 || e == 3, "expected biased experts 2/3, got {e}");
        }
        let wsum = weights.sum_axis(-1, false);
        let expected_sum = Array::from_f32_slice(&[2.0, 2.0, 2.0], &[3]);
        assert!(max_abs_diff(&wsum, &expected_sum) < 1e-5);

        // Verify hash_moe layer uses deterministic tid2eid table.
        let hash_router = DeepSeekV4Router::new(&cfg, 0).unwrap();
        assert!(hash_router.tid2eid.is_some());
        let ids = Array::from_i32_slice(&[3, 7, 3]);
        let (e1, w1) = hash_router.forward(&h, Some(&ids)).unwrap();
        let h_shifted = Array::ones_f32(&[3, 16]);
        let (e2, w2) = hash_router.forward(&h_shifted, Some(&ids)).unwrap();
        e1.eval();
        e2.eval();
        assert_eq!(e1.as_slice::<i32>(), e2.as_slice::<i32>());
        assert_eq!(
            &e1.as_slice::<i32>()[0..2],
            &e1.as_slice::<i32>()[4..6],
            "identical token IDs must route to identical experts"
        );
        assert!(max_abs_diff(&w1, &w2) < 1e-6);
    }

    #[test]
    #[serial]
    fn engram_gpu_hash_parity_and_streaming_decode_parity() {
        random::seed(11);
        let cfg = tiny_v41_flash_config();
        let engram = DeepSeekV4Engram::new(&cfg, 0, true).unwrap();
        let tokens = vec![5i64, 9, 2, 11, 7, 13];
        let ids = Array::from_i32_slice_shaped(
            &tokens.iter().map(|&t| t as i32).collect::<Vec<_>>(),
            &[1, tokens.len() as i32],
        );

        let gpu_rows = engram.hash_rows_gpu(&ids, None).unwrap();
        gpu_rows.eval();
        let ctx = vec![engram.hash.eos; engram.hash.ngram_size - 1];
        let cpu_rows = engram.hash.rows_for(&ctx, &tokens);
        assert_eq!(gpu_rows.as_slice::<i32>(), cpu_rows.as_slice());

        let streams = random::uniform_range(-0.5, 0.5, &[1, 6, 4, 16], Dtype::Float32);
        let full_out = engram.forward(&streams, &ids, None).unwrap();

        let mut st = EngramLayerState::default();
        let mut chunks = Vec::new();
        for pos in 0..6 {
            let s_tok = ops::slice_axis(&streams, 1, pos, pos + 1);
            let id_tok = ops::slice_axis(&ids, 1, pos, pos + 1);
            chunks.push(engram.forward(&s_tok, &id_tok, Some(&mut st)).unwrap());
        }
        let refs: Vec<&Array> = chunks.iter().collect();
        let stream_out = ops::concatenate_axis(&refs, 1);
        let diff = max_abs_diff(&full_out, &stream_out);
        assert!(diff < 1e-5, "Engram streaming vs full diff: {diff}");
    }

    #[test]
    #[serial]
    fn deepseek_v4_hybrid_multistep_kv_cache_parity() {
        random::seed(19);
        let cfg = tiny_v4_config();
        let mut model = DeepSeekV4ForCausalLM::new(cfg.clone()).unwrap();
        model.eval().unwrap();

        let ids = Array::from_i32_slice_shaped(&[1, 5, 9, 12, 3, 7], &[1, 6]);
        let full_logits = model.forward(&ids, None).unwrap();

        let mut cache = model.create_cache(16);
        let prefill = ops::slice_axis(&ids, 1, 0, 3);
        let mut step_logits = vec![
            model
                .forward_with_caches(&prefill, None, Some(&mut cache))
                .unwrap(),
        ];
        for pos in 3..6 {
            let tok = ops::slice_axis(&ids, 1, pos, pos + 1);
            step_logits.push(
                model
                    .forward_with_caches(&tok, None, Some(&mut cache))
                    .unwrap(),
            );
        }
        let refs: Vec<&Array> = step_logits.iter().collect();
        let cached_logits = ops::concatenate_axis(&refs, 1);
        let diff = max_abs_diff(&full_logits, &cached_logits);
        assert!(diff < 1e-4, "DeepSeek-V4 hybrid cache parity diff: {diff}");
    }

    #[test]
    #[serial]
    fn deepseek_v41_flash_mla_sharing_engram_hash_moe_parity_and_mtp() {
        random::seed(29);
        let cfg = tiny_v41_flash_config();
        let mut model = DeepSeekV4ForCausalLM::new(cfg.clone()).unwrap();
        model.eval().unwrap();

        // Followers (layers 2 and 3) share KV slots with donors (0 and 1).
        let mut cache = model.create_cache(16);
        assert_eq!(cache.config().layer_shape(2), (0, 0, 0));
        assert_eq!(cache.config().layer_shape(3), (0, 0, 0));
        assert_eq!(cache.config().layer_shape(0), (1, 4, 8));
        assert_eq!(cache.config().layer_shape(1), (1, 4, 8));
        assert_eq!(cache.config().layer_shape(4), (1, 4, 1)); // layer 0 indexer slot
        assert_eq!(cache.config().layer_shape(6), (0, 0, 0)); // layer 2 reuses donor indexer

        let ids = Array::from_i32_slice_shaped(&[4, 8, 2, 15, 6], &[1, 5]);
        let full_logits = model.forward(&ids, None).unwrap();

        let mut eng_cache = EngramCache::new(cfg.num_hidden_layers as usize);
        let prefill = ops::slice_axis(&ids, 1, 0, 2);
        let mut step_logits = vec![
            model
                .forward_with_engram_caches(&prefill, None, Some(&mut cache), Some(&mut eng_cache))
                .unwrap(),
        ];
        for pos in 2..5 {
            let tok = ops::slice_axis(&ids, 1, pos, pos + 1);
            step_logits.push(
                model
                    .forward_with_engram_caches(&tok, None, Some(&mut cache), Some(&mut eng_cache))
                    .unwrap(),
            );
        }
        let refs: Vec<&Array> = step_logits.iter().collect();
        let cached_logits = ops::concatenate_axis(&refs, 1);
        let diff = max_abs_diff(&full_logits, &cached_logits);
        assert!(
            diff < 1e-4,
            "DeepSeek-V4.1 Flash MLA+sharing+Engram+hash_moe parity diff: {diff}"
        );

        // Embeddings forward path works cleanly (without token_ids).
        let emb = model.model.embed_tokens.forward(&ids);
        let emb_out = model
            .forward_embeddings_with_caches(&emb, None, None, None)
            .unwrap();
        assert_eq!(emb_out.shape(), &[1, 5, cfg.vocab_size]);

        // MTP module forward path.
        let h_prev = model.model.forward(&ids, None).unwrap();
        let mtp_out = model.mtp_modules[0]
            .forward(&h_prev, &emb, None, Some(&ids))
            .unwrap();
        assert_eq!(mtp_out.shape(), &[1, 5, cfg.hidden_size]);
    }

    #[test]
    fn sanitize_weights_remaps_aliases_and_stacks_experts() {
        let mut raw = HashMap::new();
        raw.insert(
            "model.layers.0.self_attn.q_idx_proj.weight".to_string(),
            Array::zeros_f32(&[4, 8]),
        );
        raw.insert(
            "model.layers.0.self_attn.k_idx_proj.weight".to_string(),
            Array::zeros_f32(&[4, 8]),
        );
        raw.insert(
            "model.layers.0.engram.embeddings.weight".to_string(),
            Array::zeros_f32(&[16, 4]),
        );
        raw.insert(
            "model.hyper_head.hc_base".to_string(),
            Array::zeros_f32(&[4]),
        );
        for e in 0..2 {
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                raw.insert(
                    format!("model.layers.0.mlp.experts.{e}.{proj}.weight"),
                    Array::full(&[4, 4], e as f32, Dtype::Float32),
                );
            }
        }
        let clean = sanitize_weights(raw).unwrap();
        assert!(clean.contains_key("model.layers.0.self_attn.indexer.wq_b.weight"));
        assert!(clean.contains_key("model.layers.0.self_attn.indexer.wk.weight"));
        assert!(clean.contains_key("model.layers.0.engram.ngram_embedding.weight"));
        assert!(clean.contains_key("model.hc_head.hc_base"));
        assert_eq!(
            clean["model.layers.0.mlp.switch_mlp.gate_proj.weight"].shape(),
            &[2, 4, 4]
        );
    }

    #[test]
    #[serial]
    fn gqa_sliding_attention_and_placeholder_loading_build() {
        let mut cfg = tiny_v4_config();
        cfg.shared_kv_mqa = false;
        cfg.num_key_value_heads = Some(2);
        cfg.use_qk_norm = true;
        let mut model = DeepSeekV4ForCausalLM::new(cfg.clone()).unwrap();
        let ids = Array::from_i32_slice_shaped(&[1, 2, 3, 4, 5], &[1, 5]);
        let full = model.forward(&ids, None).unwrap();
        let mut cache = model.create_cache(16);
        let p = ops::slice_axis(&ids, 1, 0, 2);
        let mut parts = vec![
            model
                .forward_with_caches(&p, None, Some(&mut cache))
                .unwrap(),
        ];
        for i in 2..5 {
            let t = ops::slice_axis(&ids, 1, i, i + 1);
            parts.push(
                model
                    .forward_with_caches(&t, None, Some(&mut cache))
                    .unwrap(),
            );
        }
        let refs: Vec<&Array> = parts.iter().collect();
        let cat = ops::concatenate_axis(&refs, 1);
        assert!(max_abs_diff(&full, &cat) < 1e-4);

        let ph = DeepSeekV4ForCausalLM::new_for_loading(cfg).unwrap();
        assert!(ph.requires_expert_offloading());
    }
}
