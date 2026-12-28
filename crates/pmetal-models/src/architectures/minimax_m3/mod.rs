//! MiniMax M3 text decoders.
//!
//! M3.1 Flash uses a block indexer for each KV group, centered RMS norms,
//! partial RoPE, sigmoid expert routing and clipped SwiGLU.
//! The hybrid M3 decoder supports a different attention schedule.
//!
//! - Hybrid per-layer attention schedule (`"lightning_attention"` and `"full_attention"`,
//!   parsed from `layer_types`, `attn_type_list` (`0 = lightning`, `1 = full`), or
//!   `lightning_interval`)
//! - Causal chunked Lightning Attention with per-head exponential decay slopes,
//!   per-head QK RMSNorm, SiLU feature maps, output RMSNorm, sigmoid output gate
//!   (`g_proj`), and `MambaCache` recurrent state for O(1) incremental decode
//! - Standard GQA full-attention layers with QK RMSNorm and partial/full RoPE
//!   (via [`crate::common::GqaAttention`])
//! - Sparse routed [`crate::common::switch_mlp::SwitchMlp`] MoE + optional shared experts + dense prefix layers,
//!   with runtime [`MoeRoutingOverride`] and full [`crate::common::MoeOffloadable`] support.

mod attention;
mod config;
mod mixed;
mod moe;
mod sparse;
pub(crate) mod stream;
mod vision;

pub use attention::{MiniMaxM3Attention, MiniMaxM3LightningAttention};
pub use config::{MiniMaxM3Config, SparseAttentionConfig};
pub use moe::{MiniMaxM3DecoderLayer, MiniMaxM3FeedForward, MiniMaxM3MoeBlock, MiniMaxM3Router};
pub use vision::{
    MiniMaxM3VLMultiModalProjector, MiniMaxM3VLPatchEmbed, MiniMaxM3VLPatchMerger,
    MiniMaxM3VLVisionAttention, MiniMaxM3VLVisionBlock, MiniMaxM3VLVisionMlp,
    MiniMaxM3VLVisionModel, MiniMaxM3VisionConfig, axial_rope_axis_dims, build_3d_axial_rope,
    is_minimax_m3_vl_vision_key, sanitize_minimax_m3_vision_key,
    sanitize_minimax_m3_vision_weights,
};

use std::collections::HashMap;
use std::path::Path;

use pmetal_cache::kv_cache::{KVCache, KVCacheConfig, MambaCache};
use pmetal_cache::speculative::SpecCapture;
use pmetal_runtime::compat::{Array, Exception, Module, nn};
use pmetal_runtime::decode::last_token_hidden;
use pmetal_runtime::impl_module_params;

use crate::checkpointing::checkpointed_layer;
use crate::common::switch_mlp::SwitchMlp;
use crate::common::{build_lm_head, build_rms_norm, project_lm_head};
use crate::impl_causal_lm_model;
use crate::loader::experts::stack_experts;
use crate::loader::{LoadError, LoadPolicy};
use crate::moe_routing::MoeRoutingOverride;

/// Base MiniMax-M3 hybrid transformer model trunk.
#[derive(Debug, Clone)]
pub struct MiniMaxM3Model {
    pub config: MiniMaxM3Config,
    pub embed_tokens: nn::Embedding,
    pub layers: Vec<MiniMaxM3DecoderLayer>,
    pub norm: nn::RmsNorm,
    pub grad_checkpoint: bool,
}
impl_module_params!(MiniMaxM3Model; embed_tokens, layers, norm);

impl MiniMaxM3Model {
    pub fn new(config: MiniMaxM3Config) -> Result<Self, Exception> {
        config.validate()?;
        let layer_types = config.effective_layer_types();
        let embed_tokens = nn::Embedding::new(config.vocab_size, config.hidden_size)?;
        let layers = layer_types
            .iter()
            .enumerate()
            .map(|(i, ty)| MiniMaxM3DecoderLayer::new(&config, i, ty))
            .collect::<Result<Vec<_>, _>>()?;
        let mut norm = build_rms_norm(config.hidden_size, config.rms_norm_eps)?;
        if config.use_gemma_norm {
            sparse::init_centered(&mut norm);
        }
        Ok(Self {
            config,
            embed_tokens,
            layers,
            norm,
            grad_checkpoint: false,
        })
    }

    pub fn forward(&mut self, input_ids: &Array, mask: Option<&Array>) -> Result<Array, Exception> {
        self.forward_with_caches(input_ids, mask, None, None, None, None)
    }

    pub fn forward_with_positions(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        self.forward_with_caches(input_ids, mask, None, None, positions, None)
    }

    pub fn forward_with_caches(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
        positions: Option<&Array>,
        capture: Option<&mut SpecCapture>,
    ) -> Result<Array, Exception> {
        let hidden = Module::forward(&mut self.embed_tokens, input_ids)?;
        self.forward_embeddings_with_caches(
            &hidden,
            mask,
            kv_cache,
            mamba_cache,
            positions,
            capture,
        )
    }

    /// Run the decoder stack directly on pre-computed embeddings `[B, S, H]`,
    /// validating sparse-attention KV/index cache slots before any write.
    pub fn forward_embeddings_with_caches(
        &mut self,
        inputs_embeds: &Array,
        mask: Option<&Array>,
        mut kv_cache: Option<&mut KVCache>,
        mut mamba_cache: Option<&mut MambaCache>,
        positions: Option<&Array>,
        mut capture: Option<&mut SpecCapture>,
    ) -> Result<Array, Exception> {
        // Check the entire layout before appending even the first index key.
        if let (Some(index), Some(cache)) =
            (&self.config.sparse_attention_config, kv_cache.as_deref())
        {
            let cfg = cache.config();
            let n = self.layers.len();
            let d = self.config.get_head_dim() as usize;
            let main = (self.config.num_kv_heads() as usize, d, d);
            if cfg.num_layers != 2 * n
                || cfg.mode != pmetal_cache::kv_cache::CacheMode::Standard
                || (0..2 * n).any(|slot| {
                    let shape = if slot < n {
                        main
                    } else {
                        (1, index.sparse_index_dim as usize, 1)
                    };
                    cfg.layer_shape(slot) != shape
                        || cfg.sliding_window_for(slot).is_some()
                        || cache.rope_offset_for(slot) != cache.rope_offset_for(0)
                })
            {
                return Err(Exception::custom(
                    "MiniMax sparse attention needs aligned full-history KV and index slots from create_cache",
                ));
            }
        }
        let mut hidden = inputs_embeds.clone();
        let use_ckpt = self.grad_checkpoint && kv_cache.is_none() && mamba_cache.is_none();

        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            let layer_kv = kv_cache.as_deref_mut().map(|c| (c, layer_idx));
            let layer_ssm = mamba_cache
                .as_deref_mut()
                .and_then(|mc| mc.get_mut(layer_idx));
            hidden = if use_ckpt {
                checkpointed_layer(layer, &hidden, mask, positions, |l, x, m, p| {
                    l.forward_with_caches(x, m, None, None, p)
                })?
            } else {
                layer.forward_with_caches(&hidden, mask, layer_kv, layer_ssm, positions)?
            };
            if let Some(buf) = capture.as_deref_mut()
                && buf.wants_hidden_for(layer_idx)
            {
                buf.record_hidden(layer_idx, hidden.clone());
            }
        }
        if self.config.use_gemma_norm {
            Ok(sparse::centered(&self.norm, &hidden))
        } else {
            Module::forward(&mut self.norm, &hidden)
        }
    }
}

/// Full MiniMax-M3 / MiniMax-M3.1-Flash causal language model (with optional
/// MiniMax-M3-VL vision tower, patch merger, and multimodal projector).
#[derive(Debug, Clone)]
pub struct MiniMaxM3ForCausalLM {
    pub model: MiniMaxM3Model,
    pub lm_head: Option<nn::Linear>,
    pub vision_tower: Option<MiniMaxM3VLVisionModel>,
    pub patch_merger: Option<MiniMaxM3VLPatchMerger>,
    pub mm_projector: Option<MiniMaxM3VLMultiModalProjector>,
}
impl_module_params!(MiniMaxM3ForCausalLM; model, lm_head, vision_tower, patch_merger, mm_projector);

impl MiniMaxM3ForCausalLM {
    pub fn new(config: MiniMaxM3Config) -> Result<Self, Exception> {
        config.validate()?;
        let lm_head = build_lm_head(
            config.hidden_size,
            config.vocab_size,
            config.tie_word_embeddings,
        )?;
        let model = MiniMaxM3Model::new(config)?;
        Ok(Self {
            model,
            lm_head,
            vision_tower: None,
            patch_merger: None,
            mm_projector: None,
        })
    }

    /// Construct for checkpoint loading with vision modules unattached (so
    /// [`LoadPolicy::strict()`] validates only the text trunk) and placeholder
    /// embedding / LM-head tensors to reduce peak memory before assignment.
    pub fn new_for_loading(config: MiniMaxM3Config) -> Result<Self, Exception> {
        config.validate()?;
        let lm_head = (!config.tie_word_embeddings).then(nn::Linear::placeholder);
        let mut model = MiniMaxM3Model::new(config)?;
        model.embed_tokens = crate::common::placeholder_embedding();
        Ok(Self {
            model,
            lm_head,
            vision_tower: None,
            patch_merger: None,
            mm_projector: None,
        })
    }

    /// Whether the vision tower, patch merger, and multimodal projector are all attached.
    pub fn has_vision(&self) -> bool {
        self.vision_tower.is_some() && self.patch_merger.is_some() && self.mm_projector.is_some()
    }

    /// Lazily attach the MiniMax-M3-VL vision tower, patch merger, and
    /// multimodal projector (typically after strict text-trunk loading).
    pub fn attach_vision(&mut self, vision_config: MiniMaxM3VisionConfig) -> Result<(), Exception> {
        vision_config.validate()?;
        let merge_size = self
            .model
            .config
            .spatial_merge_size
            .map(|m| m as i32)
            .unwrap_or(vision_config.spatial_merge_size);
        let proj_hidden = self
            .model
            .config
            .projector_hidden_size
            .unwrap_or(vision_config.out_hidden_size);
        let tower = MiniMaxM3VLVisionModel::new(vision_config.clone())?;
        let merger = MiniMaxM3VLPatchMerger::new(
            vision_config.hidden_size,
            merge_size,
            vision_config.out_hidden_size,
            vision_config.rms_norm_eps,
        )?;
        let projector = MiniMaxM3VLMultiModalProjector::new(
            vision_config.out_hidden_size,
            proj_hidden,
            self.model.config.hidden_size,
        )?;
        self.vision_tower = Some(tower);
        self.patch_merger = Some(merger);
        self.mm_projector = Some(projector);
        Ok(())
    }

    /// Run a multimodal forward pass: encode image/video patches (2D flattened
    /// patches, 4D `[B, C, H, W]`, or 5D `[B, C, T, H, W]`), merge `m × m`
    /// spatial neighborhoods, project to text `hidden_size`, scatter into
    /// `image_token_id` positions, and run the text decoder with optional KV /
    /// Mamba caches.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_multimodal(
        &mut self,
        input_ids: &Array,
        pixel_values: &Array,
        grid_thw: &[[usize; 3]],
        image_token_id: Option<i32>,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let img_tok = image_token_id
            .or(self.model.config.image_token_index)
            .ok_or_else(|| {
                Exception::custom(
                    "MiniMaxM3ForCausalLM::forward_multimodal: image_token_id not provided and config.image_token_index is unset",
                )
            })?;
        let tower = self.vision_tower.as_mut().ok_or_else(|| {
            Exception::custom("MiniMaxM3ForCausalLM: vision_tower is not attached")
        })?;
        let merger = self.patch_merger.as_mut().ok_or_else(|| {
            Exception::custom("MiniMaxM3ForCausalLM: patch_merger is not attached")
        })?;
        let projector = self.mm_projector.as_mut().ok_or_else(|| {
            Exception::custom("MiniMaxM3ForCausalLM: mm_projector is not attached")
        })?;
        let (vision_hidden, effective_grids) = tower.forward(pixel_values, Some(grid_thw))?;
        let merged = merger.forward(&vision_hidden, &effective_grids)?;
        let image_features = projector.forward(&merged)?;
        let text_embeds = Module::forward(&mut self.model.embed_tokens, input_ids)?;
        if text_embeds.ndim() != 3 || text_embeds.dim(2) != image_features.dim(1) {
            return Err(Exception::custom(format!(
                "MiniMaxM3ForCausalLM::forward_multimodal: text embedding shape {:?} does not match projected image feature width {}",
                text_embeds.shape(),
                image_features.dim(1)
            )));
        }
        let combined = super::llama4_vision::merge_image_features(
            &text_embeds,
            input_ids,
            &image_features,
            img_tok,
        )?;
        let hidden = self.model.forward_embeddings_with_caches(
            &combined,
            mask,
            kv_cache,
            mamba_cache,
            positions,
            None,
        )?;
        self.lm_head_forward(&hidden)
    }

    fn lm_head_forward(&mut self, hidden_states: &Array) -> Result<Array, Exception> {
        project_lm_head(
            self.lm_head.as_mut(),
            &self.model.embed_tokens,
            hidden_states,
        )
    }

    pub fn forward(&mut self, input_ids: &Array, mask: Option<&Array>) -> Result<Array, Exception> {
        self.forward_with_hybrid_cache(input_ids, mask, None, None)
    }

    pub fn forward_with_cache(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        if cache.is_some() && self.model.config.has_lightning_layers() {
            return Err(Exception::custom(
                "MiniMax-M3 hybrid lightning-attention model requires both KVCache and \
                 MambaCache; use forward_with_hybrid_cache with create_cache() and \
                 create_mamba_cache().",
            ));
        }
        self.forward_with_hybrid_cache(input_ids, mask, cache, None)
    }

    pub fn forward_with_cache_last(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        cache: Option<&mut KVCache>,
    ) -> Result<Array, Exception> {
        if cache.is_some() && self.model.config.has_lightning_layers() {
            return Err(Exception::custom(
                "MiniMax-M3 hybrid lightning-attention model requires both KVCache and \
                 MambaCache; use forward_with_hybrid_cache_last.",
            ));
        }
        self.forward_with_hybrid_cache_last(input_ids, mask, cache, None)
    }

    pub fn forward_with_hybrid_cache(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
    ) -> Result<Array, Exception> {
        let hidden =
            self.model
                .forward_with_caches(input_ids, mask, kv_cache, mamba_cache, None, None)?;
        self.lm_head_forward(&hidden)
    }

    pub fn forward_with_hybrid_cache_last(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
    ) -> Result<Array, Exception> {
        let hidden =
            self.model
                .forward_with_caches(input_ids, mask, kv_cache, mamba_cache, None, None)?;
        let last = last_token_hidden(&hidden);
        self.lm_head_forward(&last)
    }

    pub fn forward_with_positions(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        positions: Option<&Array>,
    ) -> Result<Array, Exception> {
        let hidden = self
            .model
            .forward_with_positions(input_ids, mask, positions)?;
        self.lm_head_forward(&hidden)
    }

    pub fn forward_with_capture(
        &mut self,
        input_ids: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut KVCache>,
        mamba_cache: Option<&mut MambaCache>,
        capture: &mut SpecCapture,
    ) -> Result<Array, Exception> {
        let hidden = self.model.forward_with_caches(
            input_ids,
            mask,
            kv_cache,
            mamba_cache,
            None,
            Some(capture),
        )?;
        self.lm_head_forward(&hidden)
    }

    pub fn project_logits(&mut self, hidden_states: &Array) -> Result<Array, Exception> {
        self.lm_head_forward(hidden_states)
    }

    pub fn create_cache(&self, max_seq_len: usize) -> KVCache {
        let c = &self.model.config;
        let n = c.num_hidden_layers as usize;
        let h = c.num_kv_heads() as usize;
        let d = c.get_head_dim() as usize;
        let cfg = if let Some(index) = &c.sparse_attention_config {
            KVCacheConfig::new(2 * n, max_seq_len, h, d).with_layer_shapes(|i| {
                if i < n {
                    (h, d, d)
                } else {
                    (1, index.sparse_index_dim as usize, 1)
                }
            })
        } else {
            KVCacheConfig::new(n, max_seq_len, h, d)
        };
        KVCache::new(cfg)
    }

    /// Create the recurrent lightning-attention state cache (`None` when all layers are full attention).
    pub fn create_mamba_cache(&self) -> Option<MambaCache> {
        self.model
            .config
            .has_lightning_layers()
            .then(|| MambaCache::new(self.model.config.num_hidden_layers as usize))
    }

    pub fn config(&self) -> &MiniMaxM3Config {
        &self.model.config
    }

    pub fn enable_gradient_checkpointing(&mut self, _layers_per_block: usize) {
        self.model.grad_checkpoint = true;
    }

    pub fn disable_gradient_checkpointing(&mut self) {
        self.model.grad_checkpoint = false;
    }

    pub fn use_placeholder_experts(&mut self) {
        for layer in &mut self.model.layers {
            if let MiniMaxM3FeedForward::MoE(block) = &mut layer.mlp {
                block.switch_mlp = SwitchMlp::new_placeholder(block.top_k);
            }
        }
    }

    pub fn set_moe_routing_override(
        &mut self,
        override_cfg: MoeRoutingOverride,
    ) -> Result<(), Exception> {
        for layer in &mut self.model.layers {
            if let MiniMaxM3FeedForward::MoE(block) = &mut layer.mlp {
                block.set_routing_override(override_cfg)?;
            }
        }
        Ok(())
    }
}

crate::impl_moe_offloadable!(
    MiniMaxM3ForCausalLM,
    requires: |this| this
        .model
        .layers
        .iter()
        .any(|l| matches!(&l.mlp, MiniMaxM3FeedForward::MoE(b) if b.switch_mlp.is_placeholder())),
    offloaded: |this| this.model.layers.iter().find_map(|l| match &l.mlp {
        MiniMaxM3FeedForward::MoE(b) => b.switch_mlp.offloaded_experts(),
        MiniMaxM3FeedForward::Dense(_) => None,
    }),
    attach: |this, experts_dir, options| {
        if this.model.config.sparse_attention_config.is_some() && !experts_dir.join("layout.json").exists()
            && mixed::is_release(experts_dir).map_err(|e|Exception::custom(e.to_string()))? {
            let stream=crate::expert_offload::OffloadedExperts::open_minimax(experts_dir,&this.model.config,options)?;
            for (i,layer) in this.model.layers.iter_mut().enumerate() {
                if let MiniMaxM3FeedForward::MoE(block)=&mut layer.mlp {
                    block.switch_mlp.attach_offload(i,stream.clone());
                }
            }
            return Ok(());
        }
        let expected = this.model.config.num_local_experts as usize;
        crate::common::switch_mlp::attach_switch_mlp_offload_with_options(
            experts_dir,
            options,
            expected,
            this.model
                .layers
                .iter_mut()
                .enumerate()
                .filter_map(|(i, l)| match &mut l.mlp {
                    MiniMaxM3FeedForward::MoE(b) => Some((i, &mut b.switch_mlp)),
                    MiniMaxM3FeedForward::Dense(_) => None,
                }),
        )
    },
);

impl_causal_lm_model!(MiniMaxM3ForCausalLM, MiniMaxM3Config);

// ============================================================================
// Weight Sanitization & Loader
// ============================================================================

fn canonicalize_minimax_m3_key(key: &str) -> String {
    let mut k = key
        .strip_prefix("language_model.")
        .unwrap_or(key)
        .to_string();
    k = k.replace(".self_attn.index_", ".indexer.index_");
    k = k.replace(
        ".block_sparse_moe.e_score_correction_bias",
        ".mlp.gate.e_score_correction_bias",
    );
    if k.contains(".block_sparse_moe.") {
        k = k.replace(".block_sparse_moe.", ".mlp.");
    }
    if k.contains(".self_attn.out_proj.") {
        k = k.replace(".self_attn.out_proj.", ".self_attn.o_proj.");
    } else if k.ends_with(".self_attn.out_proj") {
        k = format!(
            "{}.self_attn.o_proj",
            &k[..k.len() - ".self_attn.out_proj".len()]
        );
    }
    k
}

/// Sanitize a MiniMax-M3 checkpoint (`block_sparse_moe` -> `mlp`, `out_proj` -> `o_proj`,
/// per-expert `w1`/`w2`/`w3` or `{gate,up,down}_proj` -> stacked `mlp.switch_mlp.*`).
pub fn sanitize_minimax_m3_weights(
    weights: HashMap<String, Array>,
) -> Result<HashMap<String, Array>, Exception> {
    let mut remapped = HashMap::with_capacity(weights.len());
    for (k, v) in weights {
        let mut nk = canonicalize_minimax_m3_key(&k);
        if nk.contains(".mlp.experts.") {
            for (src, dst) in [
                (".w1.weight", ".gate_proj.weight"),
                (".w3.weight", ".up_proj.weight"),
                (".w2.weight", ".down_proj.weight"),
            ] {
                if nk.ends_with(src) {
                    nk = format!("{}{dst}", &nk[..nk.len() - src.len()]);
                    break;
                }
            }
        }
        if remapped.insert(nk.clone(), v).is_some() {
            return Err(Exception::custom(format!(
                "duplicate MiniMax parameter {nk}"
            )));
        }
    }
    stack_experts("minimax_m3", remapped)
}

/// Load a MiniMax-M3 checkpoint under `policy` with optional routed-expert skip for SSD offload.
pub fn load_minimax_m3_weights_with_options(
    model: &mut MiniMaxM3ForCausalLM,
    model_dir: impl AsRef<Path>,
    policy: &LoadPolicy,
    skip_routed_experts: bool,
) -> Result<(), LoadError> {
    let model_dir = model_dir.as_ref();
    if mixed::is_release(model_dir)? {
        if model.model.config.sparse_attention_config.is_none() {
            return Err(LoadError::SafeTensors(
                "MiniMax MXFP8/NVFP4 requires sparse text experts".into(),
            ));
        }
        return mixed::load(model, model_dir, policy, skip_routed_experts);
    }
    // Extraction runs before canonicalization. Include checkpoint names so
    // index projections and stacked experts stay packed across the rename.
    let aliases = if policy.keep_quantized {
        crate::loader::packable_paths(model)
            .into_iter()
            .filter_map(|path| {
                let alias = path
                    .replace(".mlp.", ".block_sparse_moe.")
                    .replace(".indexer.", ".self_attn.");
                (alias != path).then_some(alias)
            })
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    crate::loader::load_prepared_filtered(
        model,
        model_dir,
        policy,
        &aliases,
        |key| {
            if [
                "vision_tower.",
                "multi_modal_projector.",
                "patch_merge_mlp.",
            ]
            .iter()
            .any(|prefix| key.starts_with(prefix))
            {
                return false;
            }
            !(skip_routed_experts
                && (key.contains(".mlp.experts.")
                    || key.contains(".mlp.switch_mlp.")
                    || key.contains(".block_sparse_moe.experts.")
                    || key.contains(".block_sparse_moe.switch_mlp.")))
        },
        |weights, packed| {
            packed.rename(canonicalize_minimax_m3_key)?;
            sanitize_minimax_m3_weights(weights).map_err(|e| LoadError::SafeTensors(e.to_string()))
        },
    )
}

/// Load a MiniMax-M3 checkpoint under `policy`.
pub fn load_minimax_m3_weights(
    model: &mut MiniMaxM3ForCausalLM,
    model_dir: impl AsRef<Path>,
    policy: &LoadPolicy,
) -> Result<(), LoadError> {
    load_minimax_m3_weights_with_options(model, model_dir, policy, false)
}

#[cfg(test)]
mod tests;
