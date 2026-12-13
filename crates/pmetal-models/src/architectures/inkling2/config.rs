//! Configuration structs for Thinking Machines Inkling 2 / Inkling 2 Loop
//! (`inkling2`, `inkling2_text`, `inkling2_loop`, `inkling2_loop_text`).

use serde::{Deserialize, Serialize};

use crate::traits::ModelConfig;

fn default_model_type() -> String {
    "inkling2_loop_text".to_string()
}
fn default_vocab_size() -> i32 {
    201_024
}
fn default_unpadded_vocab_size() -> i32 {
    200_058
}
fn default_hidden_size() -> i32 {
    2304
}
fn default_num_hidden_layers() -> i32 {
    24
}
fn default_num_attention_heads() -> i32 {
    24
}
fn default_num_key_value_heads() -> i32 {
    8
}
fn default_head_dim() -> i32 {
    128
}
fn default_sliding_window_size() -> i32 {
    1024
}
fn default_d_rel() -> i32 {
    16
}
fn default_rel_extent() -> i32 {
    1024
}
fn default_log_scaling_n_floor() -> i32 {
    8192
}
fn default_log_scaling_alpha() -> f32 {
    0.1
}
fn default_rms_norm_eps() -> f32 {
    1e-6
}
fn default_sconv_kernel_size() -> i32 {
    4
}
fn default_max_position_embeddings() -> i32 {
    1_048_576
}
fn default_n_routed_experts() -> i32 {
    128
}
fn default_num_experts_per_tok() -> i32 {
    8
}
fn default_intermediate_size() -> i32 {
    1152
}
fn default_route_scale() -> f32 {
    8.0
}
fn default_qk_l2_clip_threshold() -> f32 {
    22.627_417
}
fn default_rel_l2_clip_threshold() -> f32 {
    8.0
}
fn default_n_layers_per_attn_res_block() -> usize {
    6
}
fn default_mlp_gate_softcap() -> f32 {
    4.0
}
fn default_mlp_up_softcap() -> f32 {
    25.0
}
fn default_final_logit_softcapping() -> f32 {
    30.0
}
fn default_core_start() -> usize {
    6
}
fn default_core_end() -> usize {
    18
}
fn default_num_passes() -> usize {
    3
}
fn default_gate_rank() -> usize {
    64
}

/// Loop schedule inside `text_config.loop_config`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Inkling2LoopSchedule {
    /// Index of the first looped decoder layer (inclusive).
    #[serde(default = "default_core_start")]
    pub core_start: usize,
    /// Index after the last looped decoder layer (exclusive).
    #[serde(default = "default_core_end")]
    pub core_end: usize,
    /// Total passes over `[core_start, core_end)`.
    #[serde(default = "default_num_passes")]
    pub num_passes: usize,
    /// Rank of the cross-pass message gate projections.
    #[serde(default = "default_gate_rank")]
    pub gate_rank: usize,
    /// Whether per-token variable loop routing is enabled (must be false for fixed-loop checkpoints).
    #[serde(default)]
    pub is_varloop: bool,
}

impl Default for Inkling2LoopSchedule {
    fn default() -> Self {
        Self {
            core_start: default_core_start(),
            core_end: default_core_end(),
            num_passes: default_num_passes(),
            gate_rank: default_gate_rank(),
            is_varloop: false,
        }
    }
}

/// Text decoder configuration for Inkling 2 and Inkling 2 Loop.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Inkling2TextConfig {
    /// Model type string (`"inkling2_loop_text"`, `"inkling2_text"`, etc.).
    #[serde(default = "default_model_type")]
    pub model_type: String,
    /// Padded vocabulary size used by the input embedding table.
    #[serde(default = "default_vocab_size")]
    pub vocab_size: i32,
    /// Unpadded vocabulary size used by the LM head output projection.
    #[serde(default = "default_unpadded_vocab_size")]
    pub unpadded_vocab_size: i32,
    /// Decoder hidden dimension.
    #[serde(default = "default_hidden_size")]
    pub hidden_size: i32,
    /// Physical number of decoder layers stored in the checkpoint.
    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: i32,
    /// Full-attention query head count.
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: i32,
    /// Full-attention key/value head count.
    #[serde(default = "default_num_key_value_heads")]
    pub num_key_value_heads: i32,
    /// Full-attention head dimension.
    #[serde(default = "default_head_dim")]
    pub head_dim: i32,
    /// Sliding-window attention query head count.
    #[serde(default)]
    pub swa_num_attention_heads: Option<i32>,
    /// Sliding-window attention key/value head count.
    #[serde(default)]
    pub swa_num_key_value_heads: Option<i32>,
    /// Sliding-window attention head dimension.
    #[serde(default)]
    pub swa_head_dim: Option<i32>,
    /// Sliding attention window size in tokens.
    #[serde(default = "default_sliding_window_size", alias = "sliding_window")]
    pub sliding_window_size: i32,
    /// Relative-position state dimension per head.
    #[serde(default = "default_d_rel")]
    pub d_rel: i32,
    /// Backward distance span for relative-position bias in full-attention layers.
    #[serde(default = "default_rel_extent")]
    pub rel_extent: i32,
    /// Position threshold above which logarithmic scaling applies on full-attention layers.
    #[serde(default = "default_log_scaling_n_floor")]
    pub log_scaling_n_floor: i32,
    /// Logarithmic scaling strength.
    #[serde(default = "default_log_scaling_alpha")]
    pub log_scaling_alpha: f32,
    /// RMSNorm epsilon.
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    /// Causal short-convolution kernel size.
    #[serde(default = "default_sconv_kernel_size", alias = "conv_kernel_size")]
    pub sconv_kernel_size: i32,
    /// Maximum context length.
    #[serde(
        default = "default_max_position_embeddings",
        alias = "model_max_length"
    )]
    pub max_position_embeddings: i32,
    /// Total routed experts per MoE layer.
    #[serde(default = "default_n_routed_experts", alias = "num_local_experts")]
    pub n_routed_experts: i32,
    /// Number of active routed experts per token.
    #[serde(default = "default_num_experts_per_tok")]
    pub num_experts_per_tok: i32,
    /// Per-expert FFN intermediate size.
    #[serde(default = "default_intermediate_size", alias = "moe_intermediate_size")]
    pub intermediate_size: i32,
    /// Scaling factor applied to normalized router weights.
    #[serde(default = "default_route_scale", alias = "routed_scaling_factor")]
    pub route_scale: f32,
    /// L2 norm clip threshold for query and key head vectors.
    #[serde(default = "default_qk_l2_clip_threshold")]
    pub qk_l2_clip_threshold: f32,
    /// L2 norm clip threshold for relative-position head vectors.
    #[serde(default = "default_rel_l2_clip_threshold")]
    pub rel_l2_clip_threshold: f32,
    /// Layers per attention-residual block.
    #[serde(default = "default_n_layers_per_attn_res_block")]
    pub n_layers_per_attn_res_block: usize,
    /// Softcap for the linear gate branch in routed-expert SwiGLU.
    #[serde(default = "default_mlp_gate_softcap")]
    pub mlp_gate_softcap: f32,
    /// Softcap for the up projection in routed-expert SwiGLU.
    #[serde(default = "default_mlp_up_softcap")]
    pub mlp_up_softcap: f32,
    /// Softcap applied to output logits.
    #[serde(default = "default_final_logit_softcapping")]
    pub final_logit_softcapping: f32,
    /// Indices of sliding-window layers in native checkpoints.
    #[serde(default)]
    pub local_layer_ids: Option<Vec<usize>>,
    /// Per-layer attention type names (`"hybrid_sliding"` or `"hybrid"`).
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    /// Nested loop schedule in native `inkling2_loop` checkpoints.
    #[serde(default)]
    pub loop_config: Option<Inkling2LoopSchedule>,
    /// Flat transformers loop start index (when `loop_config` is absent).
    #[serde(default)]
    pub loop_layer_index_start: Option<usize>,
    /// Flat transformers loop end index (when `loop_config` is absent).
    #[serde(default)]
    pub loop_layer_index_end: Option<usize>,
    /// Flat transformers loop pass count (when `loop_config` is absent).
    #[serde(default)]
    pub loop_num_passes: Option<usize>,
    /// Flat transformers loop gate rank (when `loop_config` is absent).
    #[serde(default)]
    pub loop_gate_rank: Option<usize>,
    /// EOS token id (propagated from outer config when omitted in `text_config`).
    #[serde(default)]
    pub eos_token_id: Option<u32>,
    /// Torch dtype hint (`"bfloat16"`, `"float16"`, `"float32"`).
    #[serde(default)]
    pub torch_dtype: Option<String>,
}

impl Default for Inkling2TextConfig {
    fn default() -> Self {
        Self {
            model_type: default_model_type(),
            vocab_size: default_vocab_size(),
            unpadded_vocab_size: default_unpadded_vocab_size(),
            hidden_size: default_hidden_size(),
            num_hidden_layers: default_num_hidden_layers(),
            num_attention_heads: default_num_attention_heads(),
            num_key_value_heads: default_num_key_value_heads(),
            head_dim: default_head_dim(),
            swa_num_attention_heads: Some(default_num_attention_heads()),
            swa_num_key_value_heads: Some(default_num_key_value_heads()),
            swa_head_dim: Some(default_head_dim()),
            sliding_window_size: default_sliding_window_size(),
            d_rel: default_d_rel(),
            rel_extent: default_rel_extent(),
            log_scaling_n_floor: default_log_scaling_n_floor(),
            log_scaling_alpha: default_log_scaling_alpha(),
            rms_norm_eps: default_rms_norm_eps(),
            sconv_kernel_size: default_sconv_kernel_size(),
            max_position_embeddings: default_max_position_embeddings(),
            n_routed_experts: default_n_routed_experts(),
            num_experts_per_tok: default_num_experts_per_tok(),
            intermediate_size: default_intermediate_size(),
            route_scale: default_route_scale(),
            qk_l2_clip_threshold: default_qk_l2_clip_threshold(),
            rel_l2_clip_threshold: default_rel_l2_clip_threshold(),
            n_layers_per_attn_res_block: default_n_layers_per_attn_res_block(),
            mlp_gate_softcap: default_mlp_gate_softcap(),
            mlp_up_softcap: default_mlp_up_softcap(),
            final_logit_softcapping: default_final_logit_softcapping(),
            local_layer_ids: None,
            layer_types: None,
            loop_config: None,
            loop_layer_index_start: None,
            loop_layer_index_end: None,
            loop_num_passes: None,
            loop_gate_rank: None,
            eos_token_id: Some(200_006),
            torch_dtype: Some("bfloat16".to_string()),
        }
    }
}

impl Inkling2TextConfig {
    /// Physical number of decoder layers in the model weight tree.
    pub fn physical_num_layers(&self) -> usize {
        self.num_hidden_layers.max(0) as usize
    }

    /// Resolved loop schedule `(core_start, core_end, num_passes, gate_rank)`,
    /// or `None` when `num_passes <= 1`.
    pub fn loop_schedule(&self) -> Option<(usize, usize, usize, usize)> {
        if let Some(lc) = &self.loop_config {
            return (lc.num_passes > 1).then_some((
                lc.core_start,
                lc.core_end,
                lc.num_passes,
                lc.gate_rank,
            ));
        }
        if let Some(num_passes) = self.loop_num_passes {
            if num_passes > 1 {
                let start = self
                    .loop_layer_index_start
                    .unwrap_or_else(default_core_start);
                let end = self.loop_layer_index_end.unwrap_or_else(default_core_end);
                let rank = self.loop_gate_rank.unwrap_or_else(default_gate_rank);
                return Some((start, end, num_passes, rank));
            }
        }
        if self.model_type.contains("loop") {
            return Some((
                default_core_start(),
                default_core_end(),
                default_num_passes(),
                default_gate_rank(),
            ));
        }
        None
    }

    /// Logical number of layer executions (and KV cache slots) per forward pass.
    pub fn total_num_hidden_layers(&self) -> usize {
        let base = self.physical_num_layers();
        match self.loop_schedule() {
            Some((start, end, num_passes, _)) => {
                base + (num_passes - 1) * end.saturating_sub(start)
            }
            None => base,
        }
    }

    /// Whether physical layer `layer_idx` uses sliding-window attention.
    pub fn is_sliding_layer(&self, layer_idx: usize) -> bool {
        if let Some(types) = &self.layer_types {
            if let Some(t) = types.get(layer_idx) {
                return t == "hybrid_sliding";
            }
        }
        if let Some(local_ids) = &self.local_layer_ids {
            return local_ids.contains(&layer_idx);
        }
        !(layer_idx + 1).is_multiple_of(self.n_layers_per_attn_res_block.max(1))
    }

    /// Attention `(num_heads, num_kv_heads, head_dim)` for physical layer `layer_idx`.
    pub fn layer_attention_dims(&self, layer_idx: usize) -> (i32, i32, i32) {
        if self.is_sliding_layer(layer_idx) {
            (
                self.swa_num_attention_heads
                    .unwrap_or(self.num_attention_heads),
                self.swa_num_key_value_heads
                    .unwrap_or(self.num_key_value_heads),
                self.swa_head_dim.unwrap_or(self.head_dim),
            )
        } else {
            (
                self.num_attention_heads,
                self.num_key_value_heads,
                self.head_dim,
            )
        }
    }

    /// Number of causal short-convolution cache slots allocated in `MambaCache`.
    ///
    /// Four slots per logical layer execution (`k_sconv`, `v_sconv`,
    /// `post_attention_convolution`, `post_mlp_convolution`).
    pub fn conv_cache_slots(&self) -> usize {
        self.total_num_hidden_layers() * 4
    }
}

impl ModelConfig for Inkling2TextConfig {
    fn model_type(&self) -> &str {
        &self.model_type
    }

    #[allow(clippy::misnamed_getters)]
    fn vocab_size(&self) -> i32 {
        self.unpadded_vocab_size
    }

    fn hidden_size(&self) -> i32 {
        self.hidden_size
    }

    fn num_hidden_layers(&self) -> i32 {
        self.total_num_hidden_layers() as i32
    }

    fn num_attention_heads(&self) -> i32 {
        self.num_attention_heads
    }

    fn num_kv_heads(&self) -> i32 {
        self.num_key_value_heads
    }

    fn head_dim(&self) -> i32 {
        self.head_dim
    }

    fn intermediate_size(&self) -> i32 {
        self.intermediate_size
    }

    fn max_position_embeddings(&self) -> i32 {
        self.max_position_embeddings
    }

    fn norm_eps(&self) -> f32 {
        self.rms_norm_eps
    }

    fn rope_theta(&self) -> f32 {
        1_000_000.0
    }

    fn tie_word_embeddings(&self) -> bool {
        false
    }
}

fn default_vision_model_type() -> String {
    "inkling2_vision".to_string()
}
fn default_vision_hidden_size() -> i32 {
    1024
}
fn default_vision_num_hidden_layers() -> i32 {
    23
}
fn default_vision_num_attention_heads() -> i32 {
    16
}
fn default_vision_num_channels() -> i32 {
    3
}
fn default_vision_patch_size() -> i32 {
    20
}
fn default_vision_merge_size() -> i32 {
    2
}
fn default_vision_posemb_grid_size() -> i32 {
    32
}
fn default_vision_projection_hidden_dim() -> i32 {
    4096
}
fn default_vision_mlp_ratio() -> f32 {
    4.0
}
fn default_vision_layer_norm_eps() -> f32 {
    1e-5
}
fn default_vision_rope_theta() -> f32 {
    10_000.0
}

/// Optional RoPE parameter map in Hugging Face vision configs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Inkling2VisionRopeParameters {
    /// RoPE base theta (defaults to `10000.0` in Step3p7 / Inkling2 vision).
    #[serde(default = "default_vision_rope_theta")]
    pub rope_theta: f32,
}

/// Vision tower configuration (`vision_config` in Inkling 2 checkpoints).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Inkling2VisionConfig {
    /// Vision config type (`"inkling2_vision"`).
    #[serde(default = "default_vision_model_type")]
    pub model_type: String,
    /// Output width of the multimodal projector (matches text `hidden_size`).
    #[serde(default = "default_hidden_size")]
    pub text_hidden_size: i32,
    /// ViT hidden dimension.
    #[serde(default = "default_vision_hidden_size")]
    pub hidden_size: i32,
    /// Number of ViT encoder layers.
    #[serde(default = "default_vision_num_hidden_layers")]
    pub num_hidden_layers: i32,
    /// Number of attention heads in each ViT layer.
    #[serde(default = "default_vision_num_attention_heads")]
    pub num_attention_heads: i32,
    /// Image channels (3 for RGB).
    #[serde(default = "default_vision_num_channels")]
    pub num_channels: i32,
    /// Native ViT patch side in pixels.
    #[serde(default = "default_vision_patch_size", alias = "patch_size")]
    pub native_patch_size: i32,
    /// Spatial merge side (`2` merges 2x2 patches into 1 text token).
    #[serde(default = "default_vision_merge_size", alias = "spatial_merge_size")]
    pub adapter_merge_size: i32,
    /// Learned position embedding grid side (`32` -> 1024 entries).
    #[serde(default = "default_vision_posemb_grid_size")]
    pub posemb_grid_size: i32,
    /// Hidden dimension of the 2-layer vision projector MLP.
    #[serde(default = "default_vision_projection_hidden_dim")]
    pub projection_hidden_dim: i32,
    /// Whether the projector linear layers have bias.
    #[serde(default)]
    pub projector_bias: bool,
    /// ViT MLP expansion ratio relative to `hidden_size`.
    #[serde(default = "default_vision_mlp_ratio")]
    pub mlp_ratio: f32,
    /// Explicit ViT MLP intermediate size (computed from `mlp_ratio` when omitted).
    #[serde(default)]
    pub intermediate_size: Option<i32>,
    /// LayerNorm epsilon.
    #[serde(default = "default_vision_layer_norm_eps")]
    pub layer_norm_eps: f32,
    /// RoPE parameters when serialized explicitly.
    #[serde(default)]
    pub rope_parameters: Option<Inkling2VisionRopeParameters>,
}

impl Default for Inkling2VisionConfig {
    fn default() -> Self {
        Self {
            model_type: default_vision_model_type(),
            text_hidden_size: default_hidden_size(),
            hidden_size: default_vision_hidden_size(),
            num_hidden_layers: default_vision_num_hidden_layers(),
            num_attention_heads: default_vision_num_attention_heads(),
            num_channels: default_vision_num_channels(),
            native_patch_size: default_vision_patch_size(),
            adapter_merge_size: default_vision_merge_size(),
            posemb_grid_size: default_vision_posemb_grid_size(),
            projection_hidden_dim: default_vision_projection_hidden_dim(),
            projector_bias: false,
            mlp_ratio: default_vision_mlp_ratio(),
            intermediate_size: Some(4096),
            layer_norm_eps: default_vision_layer_norm_eps(),
            rope_parameters: None,
        }
    }
}

impl Inkling2VisionConfig {
    /// ViT MLP intermediate size.
    pub fn mlp_intermediate_size(&self) -> i32 {
        self.intermediate_size
            .unwrap_or((self.hidden_size as f32 * self.mlp_ratio) as i32)
    }

    /// ViT 2D axial RoPE theta base.
    pub fn rope_theta(&self) -> f32 {
        self.rope_parameters
            .as_ref()
            .map_or(default_vision_rope_theta(), |rp| rp.rope_theta)
    }

    /// Attention head dimension (`hidden_size / num_attention_heads`).
    pub fn head_dim(&self) -> i32 {
        self.hidden_size / self.num_attention_heads
    }

    /// Native patch size in pixels (`20`).
    pub fn patch_size(&self) -> i32 {
        self.native_patch_size
    }

    /// Spatial merge factor per axis (`2`).
    pub fn merge_size(&self) -> i32 {
        self.adapter_merge_size
    }

    /// Side length of one language-model image token tile (`patch_size * merge_size = 40`).
    pub fn token_tile_size(&self) -> i32 {
        self.native_patch_size * self.adapter_merge_size
    }
}

fn default_image_token_id() -> u32 {
    200_054
}

/// Top-level multimodal Inkling 2 / Inkling 2 Loop `config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Inkling2Config {
    /// Outer model type (`"inkling2_loop"` or `"inkling2"`).
    #[serde(default = "default_model_type")]
    pub model_type: String,
    /// Text sub-configuration when nested under `text_config`.
    #[serde(default)]
    pub text_config: Option<Inkling2TextConfig>,
    /// Vision sub-configuration when multimodal.
    #[serde(default)]
    pub vision_config: Option<Inkling2VisionConfig>,
    /// Placeholder token ID replaced by each encoded image token feature.
    #[serde(default = "default_image_token_id")]
    pub image_token_id: u32,
    /// Top-level EOS token ID.
    #[serde(default)]
    pub eos_token_id: Option<u32>,
    /// Top-level dtype hint.
    #[serde(default)]
    pub dtype: Option<String>,
}

impl Inkling2Config {
    /// Parse either a multimodal Inkling 2 `config.json` (with `text_config`)
    /// or a standalone text `config.json` into normalized text/vision configs.
    pub fn from_config_json(raw: &str) -> Result<Self, serde_json::Error> {
        let mut outer: Self = serde_json::from_str(raw)?;
        if outer.text_config.is_none() {
            let mut flat_text: Inkling2TextConfig = serde_json::from_str(raw)?;
            if flat_text.eos_token_id.is_none() {
                flat_text.eos_token_id = outer.eos_token_id;
            }
            outer.text_config = Some(flat_text);
        } else if let Some(ref mut tc) = outer.text_config {
            if tc.eos_token_id.is_none() {
                tc.eos_token_id = outer.eos_token_id;
            }
            if tc.torch_dtype.is_none() {
                tc.torch_dtype = outer.dtype.clone();
            }
        }
        Ok(outer)
    }

    /// Borrow the normalized text configuration.
    pub fn text(&self) -> Option<&Inkling2TextConfig> {
        self.text_config.as_ref()
    }
}
