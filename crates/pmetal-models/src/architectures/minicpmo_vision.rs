//! MiniCPM-o 5.5 vision tower (`vpm.*` + `vpm.vit_merger.*` + `resampler.*`)
//! and Canvas 3-D M-RoPE position computation (`mrope_canvas.py`).
//!
//! Architecture (ported from `modeling_minicpmo.py` and `modeling_minicpmv4_7.py`):
//! - **Embeddings (`vpm.embeddings`)**: SigLIP-style `Conv2d` patch embedding
//!   (`kernel = stride = patch_size = 14`) plus a learned square 2-D position table
//!   indexed by nearest-neighbor grid coordinates (`get_vision_nearest_position_ids`).
//! - **Encoder (`vpm.encoder.layers`)**: 27 transformer blocks (last layer dropped
//!   when `drop_vision_last_layer = true`, running layers `0..26`) with pre-LayerNorm
//!   (`eps = 1e-6`), per-slice bidirectional multi-head attention, and `gelu_pytorch_tanh`
//!   MLP.
//! - **Window-Attention Merger (`vpm.vit_merger`)**: inserted after `insert_layer_id`
//!   (`6`) when `downsample_mode != "4x"`. Performs 2×2 windowed self-attention, then
//!   concatenates each 2×2 window through `pre_norm -> linear_1 -> gelu_pytorch_tanh -> linear_2`
//!   plus the mean-pooled patch residual, halving each spatial dimension (4× fewer tokens).
//! - **Resampler (`resampler.mlp`)**: `MiniCPMV4_7DownsampleMLP` performing a second 2×2
//!   spatial merge via `pre_norm -> linear_1 -> gelu_erf -> linear_2` (exact erf GELU),
//!   projecting into the language model hidden size (16× total token reduction).

use std::collections::HashMap;
use std::path::Path;

use pmetal_data::minicpm_image::{MiniCpmImageConfig, MiniCpmProcessedImage, find_image_bounds};
use pmetal_runtime::compat::{Array, Dtype, Exception, Param, nn, ops};
use serde::Deserialize;

use super::qwen3_5_vision::MropePositions;
use super::utils::{gelu_erf, gelu_tanh};

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

fn default_hidden_size() -> usize {
    1152
}
fn default_intermediate_size() -> usize {
    4304
}
fn default_num_hidden_layers() -> usize {
    27
}
fn default_num_attention_heads() -> usize {
    16
}
fn default_num_channels() -> usize {
    3
}
fn default_image_size() -> usize {
    980
}
fn default_patch_size() -> usize {
    14
}
fn default_layer_norm_eps() -> f32 {
    1e-6
}
fn default_insert_layer_id() -> i32 {
    6
}
fn default_window_kernel_size() -> [usize; 2] {
    [2, 2]
}
fn default_merge_kernel_size() -> [usize; 2] {
    [2, 2]
}
fn default_merger_times() -> usize {
    1
}
fn default_downsample_mode() -> String {
    "16x".to_string()
}
fn default_drop_last() -> bool {
    true
}

/// `MiniCPMV4_7VisionConfig` parsed from `config.json`'s `vision_config`.
#[derive(Debug, Clone, Deserialize)]
pub struct MiniCpmOVisionConfig {
    /// Vision encoder width (`1152`).
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    /// Vision encoder MLP width (`4304`).
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: usize,
    /// Total vision encoder layers in the checkpoint (`27`).
    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: usize,
    /// Number of attention heads (`16`).
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: usize,
    /// Input channels (`3`).
    #[serde(default = "default_num_channels")]
    pub num_channels: usize,
    /// Base image size for the learned position table (`980` -> `70×70`).
    #[serde(default = "default_image_size")]
    pub image_size: usize,
    /// Patch side in pixels (`14`).
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    /// LayerNorm epsilon (`1e-6`).
    #[serde(default = "default_layer_norm_eps")]
    pub layer_norm_eps: f32,
    /// Encoder layer index after which `vit_merger` runs (`6`).
    #[serde(default = "default_insert_layer_id")]
    pub insert_layer_id: i32,
    /// Window size `(h, w)` for `vit_merger` (`[2, 2]`).
    #[serde(default = "default_window_kernel_size")]
    pub window_kernel_size: [usize; 2],
}

impl Default for MiniCpmOVisionConfig {
    fn default() -> Self {
        Self {
            hidden_size: default_hidden_size(),
            intermediate_size: default_intermediate_size(),
            num_hidden_layers: default_num_hidden_layers(),
            num_attention_heads: default_num_attention_heads(),
            num_channels: default_num_channels(),
            image_size: default_image_size(),
            patch_size: default_patch_size(),
            layer_norm_eps: default_layer_norm_eps(),
            insert_layer_id: default_insert_layer_id(),
            window_kernel_size: default_window_kernel_size(),
        }
    }
}

impl MiniCpmOVisionConfig {
    /// Patches per side of the learned 2-D position table (`image_size / patch_size`).
    pub fn num_patches_per_side(&self) -> usize {
        self.image_size / self.patch_size.max(1)
    }

    /// Number of encoder attention head dimensions.
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads.max(1)
    }
}

/// Top-level multimodal settings needed to run MiniCPM-o vision + Canvas M-RoPE.
#[derive(Debug, Clone)]
pub struct MiniCpmOMultimodalConfig {
    /// Vision tower configuration.
    pub vision: MiniCpmOVisionConfig,
    /// Language model hidden size (`2048`).
    pub llm_hidden_size: usize,
    /// Whether the last encoder layer is dropped before inference (`true`).
    pub drop_vision_last_layer: bool,
    /// `"16x"` (runs `vit_merger` + `resampler`) or `"4x"` (`resampler` only).
    pub downsample_mode: String,
    /// Kernel size for `resampler.mlp` spatial merges (`[2, 2]`).
    pub merge_kernel_size: [usize; 2],
    /// Number of sequential merge stages in `resampler.mlp` (`1`).
    pub merger_times: usize,
    /// M-RoPE mode (`"canvas"` or `"disabled"`).
    pub mrope_mode: String,
}

impl MiniCpmOMultimodalConfig {
    /// Parse MiniCPM-o multimodal configuration from a `config.json` value.
    pub fn from_config_value(root: &serde_json::Value) -> Result<Self, Exception> {
        let vc = root
            .get("vision_config")
            .filter(|v| v.is_object())
            .ok_or_else(|| Exception::custom("MiniCPM-o config missing vision_config object"))?;
        let mut vision: MiniCpmOVisionConfig = serde_json::from_value(vc.clone())
            .map_err(|e| Exception::custom(format!("MiniCPM-o vision_config: {e}")))?;
        if let Some(id) = root
            .get("insert_layer_id")
            .and_then(serde_json::Value::as_i64)
        {
            vision.insert_layer_id = id as i32;
        }
        if vision.num_attention_heads == 0
            || vision.hidden_size == 0
            || !vision
                .hidden_size
                .is_multiple_of(vision.num_attention_heads)
        {
            return Err(Exception::custom(format!(
                "invalid MiniCPM-o vision_config: hidden_size={} num_attention_heads={}",
                vision.hidden_size, vision.num_attention_heads
            )));
        }
        if vision.patch_size == 0
            || vision.image_size == 0
            || !vision.image_size.is_multiple_of(vision.patch_size)
        {
            return Err(Exception::custom(format!(
                "invalid MiniCPM-o vision_config: image_size={} patch_size={}",
                vision.image_size, vision.patch_size
            )));
        }
        if vision.window_kernel_size[0] != vision.window_kernel_size[1]
            || vision.window_kernel_size[0] == 0
        {
            return Err(Exception::custom(format!(
                "MiniCPM-o window_kernel_size must be positive square, got {:?}",
                vision.window_kernel_size
            )));
        }

        let llm_hidden_size = root
            .get("hidden_size")
            .or_else(|| root.get("text_config").and_then(|t| t.get("hidden_size")))
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| Exception::custom("MiniCPM-o config missing hidden_size"))?
            as usize;
        let drop_vision_last_layer = root
            .get("drop_vision_last_layer")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or_else(default_drop_last);
        let downsample_mode = root
            .get("downsample_mode")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(default_downsample_mode);
        let merge_kernel_size = root
            .get("merge_kernel_size")
            .and_then(serde_json::Value::as_array)
            .and_then(|a| {
                if a.len() == 2 {
                    Some([a[0].as_u64()? as usize, a[1].as_u64()? as usize])
                } else {
                    None
                }
            })
            .unwrap_or_else(default_merge_kernel_size);
        let merger_times = root
            .get("merger_times")
            .and_then(serde_json::Value::as_u64)
            .map(|n| n as usize)
            .unwrap_or_else(default_merger_times);
        let mrope_mode = root
            .get("mrope_mode")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("disabled")
            .to_string();

        if merge_kernel_size[0] == 0 || merge_kernel_size[1] == 0 {
            return Err(Exception::custom(
                "MiniCPM-o merge_kernel_size must be positive",
            ));
        }
        if merger_times == 0 {
            return Err(Exception::custom("MiniCPM-o merger_times must be >= 1"));
        }

        Ok(Self {
            vision,
            llm_hidden_size,
            drop_vision_last_layer,
            downsample_mode,
            merge_kernel_size,
            merger_times,
            mrope_mode,
        })
    }

    /// Load MiniCPM-o multimodal configuration from a model directory.
    pub fn from_model_dir(dir: &Path) -> Result<Self, Exception> {
        let text = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|e| Exception::custom(format!("{}/config.json: {e}", dir.display())))?;
        let value: serde_json::Value =
            json5::from_str(&text).map_err(|e| Exception::custom(format!("config.json: {e}")))?;
        Self::from_config_value(&value)
    }

    /// Number of encoder layers executed during forward (`26` when dropping last of `27`).
    pub fn active_vision_layers(&self) -> usize {
        if self.drop_vision_last_layer && self.vision.num_hidden_layers > 0 {
            self.vision.num_hidden_layers - 1
        } else {
            self.vision.num_hidden_layers
        }
    }

    /// Whether `vpm.vit_merger` is applied (true for `"16x"`, false for `"4x"`).
    pub fn use_vit_merger(&self) -> bool {
        self.downsample_mode != "4x" && self.vision.insert_layer_id >= 0
    }

    /// Whether Canvas 3-D M-RoPE is enabled.
    pub fn uses_mrope_canvas(&self) -> bool {
        self.mrope_mode.trim().eq_ignore_ascii_case("canvas")
    }
}

/// Whether a `model_type` is MiniCPM-o (`"minicpmo"`).
pub fn is_minicpmo_vision_model_type(model_type: &str) -> bool {
    model_type.trim().eq_ignore_ascii_case("minicpmo")
}

/// Whether `dir` holds a MiniCPM-o checkpoint with an enabled vision tower.
pub fn has_minicpmo_vision_tower(dir: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(dir.join("config.json")) else {
        return false;
    };
    let Ok(value) = json5::from_str::<serde_json::Value>(&text) else {
        return false;
    };
    let is_type = value
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .is_some_and(is_minicpmo_vision_model_type);
    let init_vision = value
        .get("init_vision")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(true);
    is_type && init_vision && MiniCpmOMultimodalConfig::from_config_value(&value).is_ok()
}

/// Whether `dir` holds a MiniCPM-o checkpoint with an enabled audio tower.
pub fn has_minicpmo_audio_tower(dir: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(dir.join("config.json")) else {
        return false;
    };
    let Ok(value) = json5::from_str::<serde_json::Value>(&text) else {
        return false;
    };
    let is_type = value
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .is_some_and(is_minicpmo_vision_model_type);
    let init_audio = value
        .get("init_audio")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(true);
    is_type
        && init_audio
        && value
            .get("audio_config")
            .is_some_and(serde_json::Value::is_object)
}

/// Whether `dir` holds a MiniCPM-o checkpoint with an enabled TTS module.
pub fn has_minicpmo_tts(dir: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(dir.join("config.json")) else {
        return false;
    };
    let Ok(value) = json5::from_str::<serde_json::Value>(&text) else {
        return false;
    };
    let is_type = value
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .is_some_and(is_minicpmo_vision_model_type);
    let init_tts = value
        .get("init_tts")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(true);
    is_type
        && init_tts
        && value
            .get("tts_config")
            .is_some_and(serde_json::Value::is_object)
}

/// Special token IDs required to locate image/slice/audio/TTS boundaries and assign Canvas M-RoPE positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MiniCpmSpecialTokenIds {
    /// `<image>` token ID.
    pub im_start_id: u32,
    /// `</image>` token ID.
    pub im_end_id: u32,
    /// `<slice>` token ID.
    pub slice_start_id: u32,
    /// `</slice>` token ID.
    pub slice_end_id: u32,
    /// Optional newline (`"\n"`) token ID separating slice rows.
    pub newline_id: Option<u32>,
    /// Optional `<|audio_start|>` token ID.
    pub audio_start_id: Option<u32>,
    /// Optional `<|audio_end|>` token ID.
    pub audio_end_id: Option<u32>,
    /// Optional `<|tts_bos|>` token ID.
    pub tts_bos_id: Option<u32>,
    /// Optional `<|tts_eos|>` token ID.
    pub tts_eos_id: Option<u32>,
}

impl MiniCpmSpecialTokenIds {
    /// Resolve special token IDs from a loaded tokenizer and image config.
    pub fn from_tokenizer(
        tokenizer: &pmetal_data::Tokenizer,
        img_cfg: &MiniCpmImageConfig,
    ) -> Result<Self, Exception> {
        let lookup = |tok: &str| {
            tokenizer.inner().token_to_id(tok).ok_or_else(|| {
                Exception::custom(format!("tokenizer missing required token {tok:?}"))
            })
        };
        let newline_id = tokenizer
            .encode("\n")
            .ok()
            .and_then(|ids| ids.first().copied());
        Ok(Self {
            im_start_id: lookup(&img_cfg.im_start)?,
            im_end_id: lookup(&img_cfg.im_end)?,
            slice_start_id: lookup(&img_cfg.slice_start)?,
            slice_end_id: lookup(&img_cfg.slice_end)?,
            newline_id,
            audio_start_id: tokenizer.inner().token_to_id("<|audio_start|>"),
            audio_end_id: tokenizer.inner().token_to_id("<|audio_end|>"),
            tts_bos_id: tokenizer.inner().token_to_id("<|tts_bos|>"),
            tts_eos_id: tokenizer.inner().token_to_id("<|tts_eos|>"),
        })
    }

    /// Locate all `[start, end)` visual feature spans inside `input_ids`.
    pub fn image_bounds(&self, input_ids: &[u32]) -> Vec<(usize, usize)> {
        find_image_bounds(
            input_ids,
            self.im_start_id,
            self.im_end_id,
            self.slice_start_id,
            self.slice_end_id,
        )
    }

    /// Locate all `[start, end)` audio feature spans inside `input_ids`
    /// (`(pos(<|audio_start|>) + 1, pos(<|audio_end|>))`).
    pub fn audio_bounds(&self, input_ids: &[u32]) -> Vec<(usize, usize)> {
        let (Some(s_id), Some(e_id)) = (self.audio_start_id, self.audio_end_id) else {
            return Vec::new();
        };
        let mut bounds = Vec::new();
        let mut i = 0usize;
        while i < input_ids.len() {
            if input_ids[i] == s_id {
                let start = i + 1;
                if let Some(rel) = input_ids[start..].iter().position(|&t| t == e_id) {
                    let end = start + rel;
                    if end > start {
                        bounds.push((start, end));
                    }
                    i = end + 1;
                    continue;
                }
            }
            i += 1;
        }
        bounds
    }
}

// ---------------------------------------------------------------------------
// Helpers & Modules
// ---------------------------------------------------------------------------

fn linear_biased(in_dim: usize, out_dim: usize) -> Result<nn::Linear, Exception> {
    nn::LinearBuilder::new(in_dim as i32, out_dim as i32)
        .bias(true)
        .build()
}

fn layer_norm(dims: usize, eps: f32) -> Result<nn::LayerNorm, Exception> {
    nn::LayerNormBuilder::new(dims as i32).eps(eps).build()
}

fn cast_dtype(x: &Array, dtype: Dtype) -> Array {
    if x.dtype() == dtype {
        x.clone()
    } else {
        x.as_dtype(dtype.as_i32())
    }
}

/// Exact port of `transformers.vision_utils.get_vision_nearest_position_ids`.
pub fn nearest_position_ids(target_sizes: &[[usize; 2]], num_patches_per_side: usize) -> Vec<i32> {
    let n = num_patches_per_side.max(1);
    let boundaries: Vec<f32> = (1..n).map(|k| k as f32 / n as f32).collect();
    let total: usize = target_sizes.iter().map(|&[h, w]| h * w).sum();
    let mut out = Vec::with_capacity(total);
    for &[h, w] in target_sizes {
        for r in 0..h {
            let hr = r as f32 / h as f32;
            let bucket_h = boundaries.partition_point(|&b| b <= hr);
            for c in 0..w {
                let wc = c as f32 / w as f32;
                let bucket_w = boundaries.partition_point(|&b| b <= wc);
                out.push((bucket_h * n + bucket_w) as i32);
            }
        }
    }
    out
}

#[derive(Debug)]
struct VisionAttention {
    num_heads: i32,
    head_dim: i32,
    scale: f32,
    q_proj: nn::Linear,
    k_proj: nn::Linear,
    v_proj: nn::Linear,
    out_proj: nn::Linear,
}

impl VisionAttention {
    fn new(hidden_size: usize, num_heads: usize) -> Result<Self, Exception> {
        let head_dim = hidden_size / num_heads;
        Ok(Self {
            num_heads: num_heads as i32,
            head_dim: head_dim as i32,
            scale: (head_dim as f32).powf(-0.5),
            q_proj: linear_biased(hidden_size, hidden_size)?,
            k_proj: linear_biased(hidden_size, hidden_size)?,
            v_proj: linear_biased(hidden_size, hidden_size)?,
            out_proj: linear_biased(hidden_size, hidden_size)?,
        })
    }

    /// Bidirectional attention over `[batch, seq_len, hidden_size]`.
    fn forward(&self, x: &Array) -> Array {
        let b = x.dim(0);
        let s = x.dim(1);
        let q = self
            .q_proj
            .forward(x)
            .reshape(&[b, s, self.num_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let k = self
            .k_proj
            .forward(x)
            .reshape(&[b, s, self.num_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let v = self
            .v_proj
            .forward(x)
            .reshape(&[b, s, self.num_heads, self.head_dim])
            .transpose_axes(&[0, 2, 1, 3]);
        let out = q
            .sdpa_with_mask(&k, &v, self.scale, None)
            .transpose_axes(&[0, 2, 1, 3])
            .reshape(&[b, s, self.num_heads * self.head_dim]);
        self.out_proj.forward(&out)
    }

    fn load(
        &mut self,
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        dtype: Dtype,
    ) -> Result<(), Exception> {
        load_linear(
            weights,
            &mut self.q_proj,
            &format!("{prefix}.q_proj"),
            dtype,
        )?;
        load_linear(
            weights,
            &mut self.k_proj,
            &format!("{prefix}.k_proj"),
            dtype,
        )?;
        load_linear(
            weights,
            &mut self.v_proj,
            &format!("{prefix}.v_proj"),
            dtype,
        )?;
        load_linear(
            weights,
            &mut self.out_proj,
            &format!("{prefix}.out_proj"),
            dtype,
        )?;
        Ok(())
    }
}

#[derive(Debug)]
struct VisionEncoderLayer {
    layer_norm1: nn::LayerNorm,
    self_attn: VisionAttention,
    layer_norm2: nn::LayerNorm,
    fc1: nn::Linear,
    fc2: nn::Linear,
}

impl VisionEncoderLayer {
    fn new(cfg: &MiniCpmOVisionConfig) -> Result<Self, Exception> {
        let h = cfg.hidden_size;
        Ok(Self {
            layer_norm1: layer_norm(h, cfg.layer_norm_eps)?,
            self_attn: VisionAttention::new(h, cfg.num_attention_heads)?,
            layer_norm2: layer_norm(h, cfg.layer_norm_eps)?,
            fc1: linear_biased(h, cfg.intermediate_size)?,
            fc2: linear_biased(cfg.intermediate_size, h)?,
        })
    }

    /// Forward over a list of slices, each `[1, h*w, D]`, so bidirectional
    /// attention never leaks across distinct slices (matches `cu_seqlens` splits).
    fn forward_slices(&self, slices: &[Array]) -> Vec<Array> {
        slices
            .iter()
            .map(|slice| {
                let normed = self.layer_norm1.forward(slice);
                let h = slice.add(&self.self_attn.forward(&normed));
                let mlp_in = self.layer_norm2.forward(&h);
                let mlp_out = self.fc2.forward(&gelu_tanh(&self.fc1.forward(&mlp_in)));
                h.add(&mlp_out)
            })
            .collect()
    }

    fn load(
        &mut self,
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        dtype: Dtype,
    ) -> Result<(), Exception> {
        load_layer_norm(
            weights,
            &mut self.layer_norm1,
            &format!("{prefix}.layer_norm1"),
            dtype,
        )?;
        self.self_attn
            .load(weights, &format!("{prefix}.self_attn"), dtype)?;
        load_layer_norm(
            weights,
            &mut self.layer_norm2,
            &format!("{prefix}.layer_norm2"),
            dtype,
        )?;
        load_linear(weights, &mut self.fc1, &format!("{prefix}.mlp.fc1"), dtype)?;
        load_linear(weights, &mut self.fc2, &format!("{prefix}.mlp.fc2"), dtype)?;
        Ok(())
    }
}

#[derive(Debug)]
struct VitWindowAttentionMerger {
    window_h: usize,
    window_w: usize,
    embed_dim: usize,
    layer_norm1: nn::LayerNorm,
    self_attn: VisionAttention,
    pre_norm: nn::LayerNorm,
    linear_1: nn::Linear,
    linear_2: nn::Linear,
}

impl VitWindowAttentionMerger {
    fn new(cfg: &MiniCpmOVisionConfig) -> Result<Self, Exception> {
        let [wh, ww] = cfg.window_kernel_size;
        let win_unit = wh * ww;
        let win_hidden = cfg.hidden_size * win_unit;
        let win_inter = cfg.intermediate_size * win_unit;
        Ok(Self {
            window_h: wh,
            window_w: ww,
            embed_dim: cfg.hidden_size,
            layer_norm1: layer_norm(cfg.hidden_size, cfg.layer_norm_eps)?,
            self_attn: VisionAttention::new(cfg.hidden_size, cfg.num_attention_heads)?,
            pre_norm: layer_norm(win_hidden, cfg.layer_norm_eps)?,
            linear_1: linear_biased(win_hidden, win_inter)?,
            linear_2: linear_biased(win_inter, cfg.hidden_size)?,
        })
    }

    fn forward_slices(
        &self,
        slices: &[Array],
        target_sizes: &[[usize; 2]],
    ) -> Result<(Vec<Array>, Vec<[usize; 2]>), Exception> {
        let wh = self.window_h as i32;
        let ww = self.window_w as i32;
        let win_tokens = wh * ww;
        let d = self.embed_dim as i32;

        let mut out_slices = Vec::with_capacity(slices.len());
        let mut out_sizes = Vec::with_capacity(slices.len());
        for (slice, &[h, w]) in slices.iter().zip(target_sizes.iter()) {
            if !h.is_multiple_of(self.window_h) || !w.is_multiple_of(self.window_w) {
                return Err(Exception::custom(format!(
                    "MiniCPM-o patch grid ({h}, {w}) not divisible by window_kernel_size ({}, {})",
                    self.window_h, self.window_w
                )));
            }
            let nh = (h / self.window_h) as i32;
            let nw = (w / self.window_w) as i32;
            let n_win = nh * nw;

            let residual = slice.reshape(&[h as i32, w as i32, d]);
            let normed = self.layer_norm1.forward(&residual);
            // Reorder into [nh, nw, wh, ww, D] -> [n_win, win_tokens, D]
            let grouped_res = residual
                .reshape(&[nh, wh, nw, ww, d])
                .transpose_axes(&[0, 2, 1, 3, 4])
                .reshape(&[n_win, win_tokens, d]);
            let grouped_norm = normed
                .reshape(&[nh, wh, nw, ww, d])
                .transpose_axes(&[0, 2, 1, 3, 4])
                .reshape(&[n_win, win_tokens, d]);
            let attended = grouped_res.add(&self.self_attn.forward(&grouped_norm));
            let patch_residual = attended.mean_axis(1, false);
            let flat = attended.reshape(&[n_win, win_tokens * d]);
            let hidden = self.pre_norm.forward(&flat);
            let hidden = gelu_tanh(&self.linear_1.forward(&hidden));
            let merged = self
                .linear_2
                .forward(&hidden)
                .add(&patch_residual)
                .reshape(&[1, n_win, d]);
            out_slices.push(merged);
            out_sizes.push([nh as usize, nw as usize]);
        }
        Ok((out_slices, out_sizes))
    }

    fn load(
        &mut self,
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        dtype: Dtype,
    ) -> Result<(), Exception> {
        load_layer_norm(
            weights,
            &mut self.layer_norm1,
            &format!("{prefix}.layer_norm1"),
            dtype,
        )?;
        self.self_attn
            .load(weights, &format!("{prefix}.self_attn"), dtype)?;
        load_layer_norm(
            weights,
            &mut self.pre_norm,
            &format!("{prefix}.pre_norm"),
            dtype,
        )?;
        load_linear(
            weights,
            &mut self.linear_1,
            &format!("{prefix}.linear_1"),
            dtype,
        )?;
        load_linear(
            weights,
            &mut self.linear_2,
            &format!("{prefix}.linear_2"),
            dtype,
        )?;
        Ok(())
    }
}

#[derive(Debug)]
struct DownsampleMlp {
    pre_norm: nn::LayerNorm,
    linear_1: nn::Linear,
    linear_2: nn::Linear,
}

impl DownsampleMlp {
    fn new(in_hidden: usize, out_hidden: usize, eps: f32) -> Result<Self, Exception> {
        let merged = in_hidden * 4;
        Ok(Self {
            pre_norm: layer_norm(merged, eps)?,
            linear_1: linear_biased(merged, merged)?,
            linear_2: linear_biased(merged, out_hidden)?,
        })
    }

    /// Exact `nn.GELU()` (`gelu_erf`), matching `MiniCPMV4_7DownsampleMLP`.
    fn forward(&self, x: &Array) -> Array {
        let h = self.pre_norm.forward(x);
        let h = gelu_erf(&self.linear_1.forward(&h));
        self.linear_2.forward(&h)
    }

    fn load(
        &mut self,
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        dtype: Dtype,
    ) -> Result<(), Exception> {
        load_layer_norm(
            weights,
            &mut self.pre_norm,
            &format!("{prefix}.pre_norm"),
            dtype,
        )?;
        load_linear(
            weights,
            &mut self.linear_1,
            &format!("{prefix}.linear_1"),
            dtype,
        )?;
        load_linear(
            weights,
            &mut self.linear_2,
            &format!("{prefix}.linear_2"),
            dtype,
        )?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Weight loading helpers
// ---------------------------------------------------------------------------

fn take_tensor(
    weights: &mut HashMap<String, Array>,
    key: &str,
    dtype: Dtype,
) -> Result<Array, Exception> {
    let arr = weights
        .remove(key)
        .ok_or_else(|| Exception::custom(format!("MiniCPM-o vision missing tensor `{key}`")))?;
    let cast = cast_dtype(&arr, dtype);
    cast.eval();
    Ok(cast)
}

fn load_linear(
    weights: &mut HashMap<String, Array>,
    linear: &mut nn::Linear,
    prefix: &str,
    dtype: Dtype,
) -> Result<(), Exception> {
    let w = take_tensor(weights, &format!("{prefix}.weight"), dtype)?;
    let b = take_tensor(weights, &format!("{prefix}.bias"), dtype)?;
    *linear = nn::Linear::from_weight(w, Some(b));
    Ok(())
}

fn load_layer_norm(
    weights: &mut HashMap<String, Array>,
    ln: &mut nn::LayerNorm,
    prefix: &str,
    dtype: Dtype,
) -> Result<(), Exception> {
    let w = take_tensor(weights, &format!("{prefix}.weight"), dtype)?;
    let b = take_tensor(weights, &format!("{prefix}.bias"), dtype)?;
    ln.weight = Param::new(Some(w));
    ln.bias = Param::new(Some(b));
    Ok(())
}

fn normalize_vision_key(key: &str) -> Option<String> {
    if let Some(rest) = key.strip_prefix("resampler.") {
        // Legacy checkpoints store `resampler.mlp.0.mlp.{0,2}.*`.
        let renamed = rest
            .replace(".mlp.0.", ".linear_1.")
            .replace(".mlp.2.", ".linear_2.");
        return Some(format!("resampler.{renamed}"));
    }
    if key.starts_with("vit_merger.mlp.") || key.starts_with("vit_merger.layer_norm2.") {
        return None;
    }
    if key.starts_with("vit_merger.") {
        return Some(format!("vpm.{key}"));
    }
    if key.starts_with("vpm.") {
        return Some(key.to_string());
    }
    None
}

// ---------------------------------------------------------------------------
// Public Vision Model
// ---------------------------------------------------------------------------

/// Loaded MiniCPM-o 5.5 vision tower + window-attention merger + resampler.
#[derive(Debug)]
pub struct MiniCpmOVisionModel {
    /// Multimodal configuration.
    pub config: MiniCpmOMultimodalConfig,
    /// Compute dtype matching the loaded weights (default `BFloat16` / `Float32`).
    pub dtype: Dtype,
    patch_weight: Array,
    patch_bias: Array,
    position_embedding: Array,
    layers: Vec<VisionEncoderLayer>,
    vit_merger: Option<VitWindowAttentionMerger>,
    post_layernorm: nn::LayerNorm,
    resampler: Vec<DownsampleMlp>,
}

impl MiniCpmOVisionModel {
    /// Construct a freshly initialized vision tower (used by unit tests).
    pub fn new(config: MiniCpmOMultimodalConfig, dtype: Dtype) -> Result<Self, Exception> {
        let vc = &config.vision;
        let patch_dim = vc.num_channels * vc.patch_size * vc.patch_size;
        let patch_weight = ops::zeros(&[vc.hidden_size as i32, patch_dim as i32], dtype);
        let patch_bias = ops::zeros(&[vc.hidden_size as i32], dtype);
        let n_pos = vc.num_patches_per_side() * vc.num_patches_per_side();
        let position_embedding = ops::zeros(&[n_pos as i32, vc.hidden_size as i32], dtype);
        let active_layers = config.active_vision_layers();
        let layers = (0..active_layers)
            .map(|_| VisionEncoderLayer::new(vc))
            .collect::<Result<Vec<_>, _>>()?;
        let vit_merger = if config.use_vit_merger() {
            Some(VitWindowAttentionMerger::new(vc)?)
        } else {
            None
        };
        let post_layernorm = layer_norm(vc.hidden_size, vc.layer_norm_eps)?;
        let mut resampler = Vec::with_capacity(config.merger_times);
        for i in 0..config.merger_times {
            let out_dim = if i + 1 == config.merger_times {
                config.llm_hidden_size
            } else {
                vc.hidden_size
            };
            resampler.push(DownsampleMlp::new(
                vc.hidden_size,
                out_dim,
                vc.layer_norm_eps,
            )?);
        }
        Ok(Self {
            config,
            dtype,
            patch_weight,
            patch_bias,
            position_embedding,
            layers,
            vit_merger,
            post_layernorm,
            resampler,
        })
    }

    /// Load only vision tensors (`vpm.*`, `vit_merger.*`, `resampler.*`) from a
    /// checkpoint directory using selective shard loading.
    pub fn load(model_dir: impl AsRef<Path>) -> Result<Self, Exception> {
        let dir = model_dir.as_ref();
        let config = MiniCpmOMultimodalConfig::from_model_dir(dir)?;
        let active_layers = config.active_vision_layers();
        let dropped_prefix = if config.drop_vision_last_layer {
            Some(format!("vpm.encoder.layers.{active_layers}."))
        } else {
            None
        };

        let raw = crate::loader::load_weights_filtered(dir, |key| {
            let is_vis = key.starts_with("vpm.")
                || key.starts_with("vit_merger.")
                || key.starts_with("resampler.");
            if !is_vis {
                return false;
            }
            if let Some(ref dropped) = dropped_prefix
                && key.starts_with(dropped.as_str())
            {
                return false;
            }
            true
        })
        .map_err(|e| Exception::custom(format!("MiniCPM-o vision load: {e}")))?;

        let mut weights = HashMap::with_capacity(raw.len());
        for (k, v) in raw {
            if let Some(nk) = normalize_vision_key(&k) {
                weights.insert(nk, v);
            }
        }
        let dtype = weights
            .get("vpm.embeddings.patch_embedding.weight")
            .map(Array::dtype)
            .unwrap_or(Dtype::Bfloat16);

        let mut model = Self::new(config, dtype)?;
        model.load_weights(&mut weights)?;
        Ok(model)
    }

    /// Populate all parameters from a normalized weight map.
    pub fn load_weights(&mut self, weights: &mut HashMap<String, Array>) -> Result<(), Exception> {
        let vc = &self.config.vision;
        let dtype = self.dtype;
        // PyTorch Conv2d weight is [out, in, kH, kW]. Transpose to [out, kH, kW, in]
        // and flatten to [out, kH*kW*in] for exact matmul over NHWC patches.
        let conv_w = take_tensor(weights, "vpm.embeddings.patch_embedding.weight", dtype)?;
        if conv_w.ndim() != 4 {
            return Err(Exception::custom(format!(
                "expected 4-D patch_embedding.weight, got shape {:?}",
                conv_w.shape()
            )));
        }
        let out_c = conv_w.dim(0);
        let patch_dim = (vc.num_channels * vc.patch_size * vc.patch_size) as i32;
        self.patch_weight = conv_w
            .transpose_axes(&[0, 2, 3, 1])
            .reshape(&[out_c, patch_dim]);
        self.patch_weight.eval();
        self.patch_bias = take_tensor(weights, "vpm.embeddings.patch_embedding.bias", dtype)?;
        self.position_embedding =
            take_tensor(weights, "vpm.embeddings.position_embedding.weight", dtype)?;

        for (idx, layer) in self.layers.iter_mut().enumerate() {
            layer.load(weights, &format!("vpm.encoder.layers.{idx}"), dtype)?;
        }
        if let Some(ref mut merger) = self.vit_merger {
            merger.load(weights, "vpm.vit_merger", dtype)?;
        }
        load_layer_norm(
            weights,
            &mut self.post_layernorm,
            "vpm.post_layernorm",
            dtype,
        )?;
        for (i, stage) in self.resampler.iter_mut().enumerate() {
            stage.load(weights, &format!("resampler.mlp.{i}"), dtype)?;
        }
        Ok(())
    }

    /// Encode one or more preprocessed images into one feature tensor `[N_slice, llm_hidden]`
    /// per visual slice (thumbnail followed by row-major crops for each image).
    pub fn encode_images(&self, images: &[MiniCpmProcessedImage]) -> Result<Vec<Array>, Exception> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let p = self.config.vision.patch_size as i32;
        let c = self.config.vision.num_channels as i32;
        let n_side = self.config.vision.num_patches_per_side();
        let d = self.config.vision.hidden_size as i32;
        let patch_dim = c * p * p;

        let mut slices: Vec<Array> = Vec::new();
        let mut target_sizes: Vec<[usize; 2]> = Vec::new();
        let mut all_pos_ids: Vec<i32> = Vec::new();

        for image in images {
            for patch in &image.patches {
                let [h, w] = patch.pixel_size;
                let [ph, pw] = patch.target_size;
                if h != ph * self.config.vision.patch_size
                    || w != pw * self.config.vision.patch_size
                {
                    return Err(Exception::custom(format!(
                        "slice pixel_size {h}x{w} does not match target_size {ph}x{pw} with patch_size {p}"
                    )));
                }
                let arr = Array::from_f32_slice(&patch.pixels_hwc, &[h as i32, w as i32, c]);
                // Extract row-major [ph, pw, p, p, C] patches -> [ph * pw, p * p * C].
                let patches = arr
                    .reshape(&[ph as i32, p, pw as i32, p, c])
                    .transpose_axes(&[0, 2, 1, 3, 4])
                    .reshape(&[(ph * pw) as i32, patch_dim]);
                let patches = cast_dtype(&patches, self.dtype);
                let emb = patches
                    .matmul(&self.patch_weight.t())
                    .add(&self.patch_bias)
                    .reshape(&[1, (ph * pw) as i32, d]);
                slices.push(emb);
                target_sizes.push([ph, pw]);
                all_pos_ids.extend(nearest_position_ids(&[[ph, pw]], n_side));
            }
        }

        // Add learned 2-D nearest-neighbor position embeddings per slice.
        let pos_idx = Array::from_i32_slice_shaped(&all_pos_ids, &[all_pos_ids.len() as i32]);
        let pos_emb = self.position_embedding.take_axis(&pos_idx, 0);
        let mut offset = 0i32;
        for (slice, &[ph, pw]) in slices.iter_mut().zip(target_sizes.iter()) {
            let count = (ph * pw) as i32;
            let pe = ops::slice_axis(&pos_emb, 0, offset, offset + count).reshape(&[1, count, d]);
            *slice = slice.add(&pe);
            offset += count;
        }

        // Encoder blocks with intermediate 2×2 window-attention merger at insert_layer_id.
        let insert_at = if self.vit_merger.is_some() {
            usize::try_from(self.config.vision.insert_layer_id).ok()
        } else {
            None
        };
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            slices = layer.forward_slices(&slices);
            if insert_at == Some(layer_idx)
                && let Some(ref merger) = self.vit_merger
            {
                let (merged, new_sizes) = merger.forward_slices(&slices, &target_sizes)?;
                slices = merged;
                target_sizes = new_sizes;
            }
        }

        // Post-layernorm.
        for slice in &mut slices {
            *slice = self.post_layernorm.forward(slice);
        }

        // Resampler / DownsampleMLP rounds.
        let [mh, mw] = self.config.merge_kernel_size;
        let mh_i = mh as i32;
        let mw_i = mw as i32;
        for stage in &self.resampler {
            let mut next_slices = Vec::with_capacity(slices.len());
            let mut next_sizes = Vec::with_capacity(slices.len());
            for (slice, &[h, w]) in slices.iter().zip(target_sizes.iter()) {
                if !h.is_multiple_of(mh) || !w.is_multiple_of(mw) {
                    return Err(Exception::custom(format!(
                        "MiniCPM-o resampler grid ({h}, {w}) not divisible by merge_kernel_size ({mh}, {mw})"
                    )));
                }
                let nh = (h / mh) as i32;
                let nw = (w / mw) as i32;
                let cur_d = slice.dim(-1);
                let packed = slice
                    .reshape(&[nh, mh_i, nw, mw_i, cur_d])
                    .transpose_axes(&[0, 2, 1, 3, 4])
                    .reshape(&[nh * nw, mh_i * mw_i * cur_d]);
                next_slices.push(stage.forward(&packed));
                next_sizes.push([nh as usize, nw as usize]);
            }
            slices = next_slices;
            target_sizes = next_sizes;
        }

        for s in &slices {
            s.eval();
        }
        Ok(slices)
    }
}

/// High-level MiniCPM-o vision frontend bundling processor config + model + special tokens.
#[derive(Debug)]
pub struct MiniCpmOVision {
    /// Loaded vision model.
    pub model: MiniCpmOVisionModel,
    /// Image processor configuration.
    pub image_config: MiniCpmImageConfig,
    /// Special token IDs for locating visual spans and Canvas M-RoPE.
    pub special_ids: MiniCpmSpecialTokenIds,
}

/// Encoded vision features paired with prompt positions and slice bounds.
#[derive(Debug)]
pub struct EncodedMiniCpmOMedia {
    /// Per-slice vision features (`[N_i, llm_hidden]`).
    pub slice_features: Vec<Array>,
    /// Token spans `[start, end)` in the prompt corresponding to each slice.
    pub image_bounds: Vec<(usize, usize)>,
    /// Canvas 3-D M-RoPE positions (`[3, T]`).
    pub positions: MropePositions,
}

impl EncodedMiniCpmOMedia {
    /// Replace text embeddings at every `image_bounds` span with the matching slice feature tensor.
    pub fn merge(&self, text_embeddings: &Array) -> Result<Array, Exception> {
        merge_minicpmo_vision_features(text_embeddings, &self.slice_features, &self.image_bounds)
    }
}

impl MiniCpmOVision {
    /// Load vision tower, image processor config, and special token IDs from `model_dir`.
    pub fn load(
        model_dir: impl AsRef<Path>,
        tokenizer: &pmetal_data::Tokenizer,
    ) -> Result<Self, Exception> {
        let dir = model_dir.as_ref();
        let image_config = MiniCpmImageConfig::from_model_dir(dir)
            .map_err(|e| Exception::custom(e.to_string()))?;
        let special_ids = MiniCpmSpecialTokenIds::from_tokenizer(tokenizer, &image_config)?;
        let model = MiniCpmOVisionModel::load(dir)?;
        Ok(Self {
            model,
            image_config,
            special_ids,
        })
    }

    /// Encode preprocessed images and compute Canvas 3-D M-RoPE positions for `input_ids`.
    pub fn encode(
        &self,
        input_ids: &[u32],
        images: &[MiniCpmProcessedImage],
    ) -> Result<EncodedMiniCpmOMedia, Exception> {
        let image_bounds = self.special_ids.image_bounds(input_ids);
        let target_sizes: Vec<[usize; 2]> = images
            .iter()
            .flat_map(|img| img.patches.iter().map(|p| p.target_size))
            .collect();
        if image_bounds.len() != target_sizes.len() {
            return Err(Exception::custom(format!(
                "MiniCPM-o image span count ({}) does not match preprocessed slice count ({})",
                image_bounds.len(),
                target_sizes.len()
            )));
        }
        let slice_features = self.model.encode_images(images)?;
        for (i, (feat, &(s, e))) in slice_features.iter().zip(image_bounds.iter()).enumerate() {
            if feat.dim(0) as usize != e - s {
                return Err(Exception::custom(format!(
                    "MiniCPM-o slice {i} produced {} visual tokens, but prompt span has {}",
                    feat.dim(0),
                    e - s
                )));
            }
        }
        let positions = if self.model.config.uses_mrope_canvas() {
            compute_canvas_rope_index(input_ids, &image_bounds, &target_sizes, self.special_ids, 0)
        } else {
            expand_1d_positions(input_ids.len(), 0)
        };
        Ok(EncodedMiniCpmOMedia {
            slice_features,
            image_bounds,
            positions,
        })
    }
}

/// Scatter encoded per-slice features into text embeddings `[1, T, D]` at `image_bounds`.
pub fn merge_minicpmo_vision_features(
    text_embeddings: &Array,
    slice_features: &[Array],
    image_bounds: &[(usize, usize)],
) -> Result<Array, Exception> {
    if slice_features.is_empty() {
        return Ok(text_embeddings.clone());
    }
    if slice_features.len() != image_bounds.len() {
        return Err(Exception::custom(format!(
            "cannot merge {} slices into {} bounds",
            slice_features.len(),
            image_bounds.len()
        )));
    }
    let seq_len = text_embeddings.dim(1) as usize;
    let hidden = text_embeddings.dim(2);
    let dtype = text_embeddings.dtype();
    let mut parts: Vec<Array> = Vec::with_capacity(slice_features.len() * 2 + 1);
    let mut cursor = 0usize;
    for (feat, &(start, end)) in slice_features.iter().zip(image_bounds.iter()) {
        if start < cursor || end > seq_len || end - start != feat.dim(0) as usize {
            return Err(Exception::custom(format!(
                "invalid MiniCPM-o image bound ({start}, {end}) for seq_len={seq_len}, feat_len={}",
                feat.dim(0)
            )));
        }
        if start > cursor {
            parts.push(ops::slice_axis(
                text_embeddings,
                1,
                cursor as i32,
                start as i32,
            ));
        }
        let aligned = cast_dtype(feat, dtype).reshape(&[1, feat.dim(0), hidden]);
        parts.push(aligned);
        cursor = end;
    }
    if cursor < seq_len {
        parts.push(ops::slice_axis(
            text_embeddings,
            1,
            cursor as i32,
            seq_len as i32,
        ));
    }
    let refs: Vec<&Array> = parts.iter().collect();
    Ok(ops::concatenate_axis(&refs, 1))
}

/// Scatter encoded audio clip features into `text_embeddings` `[1, T, D]` across
/// `stream_input = true` 1-second spans (`modeling_minicpmo.py:820-833`).
///
/// Concatenates all clips in `audio_features` along axis 0 into one flat
/// `[total_audio_tokens, hidden]` matrix and slices sequentially across every
/// `(start, end)` span in `audio_bounds`.
pub fn merge_minicpmo_stream_audio_features(
    text_embeddings: &Array,
    audio_features: &[Array],
    audio_bounds: &[(usize, usize)],
) -> Result<Array, Exception> {
    if audio_features.is_empty() && audio_bounds.is_empty() {
        return Ok(text_embeddings.clone());
    }
    let refs: Vec<&Array> = audio_features.iter().collect();
    let flat = if refs.len() == 1 {
        refs[0].clone()
    } else {
        ops::concatenate_axis(&refs, 0)
    };
    let total_needed: usize = audio_bounds.iter().map(|&(s, e)| e.saturating_sub(s)).sum();
    if flat.dim(0) as usize != total_needed {
        return Err(Exception::custom(format!(
            "MiniCPM-o audio feature count ({}) does not match audio placeholder spans ({total_needed})",
            flat.dim(0)
        )));
    }
    let mut slices = Vec::with_capacity(audio_bounds.len());
    let mut cursor = 0i32;
    for &(s, e) in audio_bounds {
        let len = (e - s) as i32;
        slices.push(ops::slice_axis(&flat, 0, cursor, cursor + len));
        cursor += len;
    }
    merge_minicpmo_vision_features(text_embeddings, &slices, audio_bounds)
}

// ---------------------------------------------------------------------------
// Canvas 3-D M-RoPE (`mrope_canvas.py`)
// ---------------------------------------------------------------------------

/// Compute the LLM-space `(height, width)` grid for a visual span of `n_tokens`
/// produced from a ViT grid of `(vit_h, vit_w)`.
pub fn compute_llm_grid(n_tokens: usize, vit_h: usize, vit_w: usize) -> (usize, usize) {
    if n_tokens == 0 || vit_h == 0 || vit_w == 0 {
        return (0, 0);
    }
    let vit_total = vit_h * vit_w;
    if vit_total == n_tokens {
        return (vit_h, vit_w);
    }
    if vit_total < n_tokens {
        return (0, 0);
    }
    let factor = ((vit_total as f64) / (n_tokens as f64))
        .sqrt()
        .round_ties_even() as usize;
    if factor > 0
        && vit_h.is_multiple_of(factor)
        && vit_w.is_multiple_of(factor)
        && (vit_h / factor) * (vit_w / factor) == n_tokens
    {
        return (vit_h / factor, vit_w / factor);
    }
    let ratio = (vit_h as f64) / (vit_w as f64);
    let width = ((n_tokens as f64) / ratio)
        .sqrt()
        .round_ties_even()
        .max(1.0) as usize;
    let height = n_tokens / width;
    if height > 0 && height * width == n_tokens {
        (height, width)
    } else {
        (0, 0)
    }
}

/// Build sequential 1-D positions `[start_pos, start_pos + seq_len)` broadcast to `[3, seq_len]`.
pub fn expand_1d_positions(seq_len: usize, start_pos: i32) -> MropePositions {
    let mut positions = Vec::with_capacity(3 * seq_len);
    for _ in 0..3 {
        for i in 0..seq_len {
            positions.push(start_pos + i as i32);
        }
    }
    MropePositions {
        positions,
        len: seq_len,
        next_position: start_pos + seq_len as i32,
    }
}

fn linspace_round_long(max_val: usize, steps: usize) -> Vec<i32> {
    if steps == 0 {
        return Vec::new();
    }
    if steps == 1 {
        return vec![0];
    }
    let denom = (steps - 1) as f64;
    let span = max_val as f64;
    (0..steps)
        .map(|i| ((i as f64 * span) / denom).round_ties_even() as i32)
        .collect()
}

#[derive(Clone)]
struct RawImageGroup {
    thumbnail: (usize, usize, usize),
    slices: Vec<(usize, usize, usize)>,
}

/// Exact port of `mrope_canvas.compute_canvas_rope_index` for a single unpadded prompt.
pub fn compute_canvas_rope_index(
    input_ids: &[u32],
    image_bounds: &[(usize, usize)],
    target_sizes: &[[usize; 2]],
    special_ids: MiniCpmSpecialTokenIds,
    start_pos: i32,
) -> MropePositions {
    let seq_len = input_ids.len();
    if image_bounds.is_empty() || target_sizes.is_empty() || seq_len == 0 {
        return expand_1d_positions(seq_len, start_pos);
    }

    let is_structural = |tok: u32| {
        tok == special_ids.im_start_id
            || tok == special_ids.im_end_id
            || tok == special_ids.slice_start_id
            || tok == special_ids.slice_end_id
    };
    let is_gap_ok = |tok: u32| is_structural(tok) || special_ids.newline_id == Some(tok);

    // Group thumbnail + following <slice> blocks.
    let mut raw_groups: Vec<RawImageGroup> = Vec::new();
    for (gi, &(bs, be)) in image_bounds.iter().enumerate() {
        let is_slice = bs > 0 && bs <= seq_len && input_ids[bs - 1] == special_ids.slice_start_id;
        if is_slice && let Some(cur) = raw_groups.last_mut() {
            cur.slices.push((bs, be, gi));
        } else {
            raw_groups.push(RawImageGroup {
                thumbnail: (bs, be, gi),
                slices: Vec::new(),
            });
        }
    }

    let group_end_pos = |g: &RawImageGroup| -> usize {
        let mut ge = g.slices.last().map_or(g.thumbnail.1, |s| s.1);
        while ge < seq_len && is_structural(input_ids[ge]) {
            ge += 1;
        }
        ge.min(seq_len)
    };
    let is_tight_gap = |prev: &RawImageGroup, next: &RawImageGroup| -> bool {
        let ge = group_end_pos(prev);
        let ns = next.thumbnail.0.saturating_sub(1);
        input_ids
            .get(ge..ns)
            .is_some_and(|gap| gap.iter().all(|&t| is_gap_ok(t)))
    };

    // Merge consecutive tightly-adjacent groups into video groups.
    let mut merged_groups: Vec<Vec<RawImageGroup>> = Vec::new();
    let mut i_g = 0usize;
    while i_g < raw_groups.len() {
        let mut frames = vec![raw_groups[i_g].clone()];
        let mut j_g = i_g + 1;
        while j_g < raw_groups.len() && is_tight_gap(&raw_groups[j_g - 1], &raw_groups[j_g]) {
            frames.push(raw_groups[j_g].clone());
            j_g += 1;
        }
        merged_groups.push(frames);
        i_g = j_g;
    }

    let mut axes = [
        vec![0i32; seq_len],
        vec![0i32; seq_len],
        vec![0i32; seq_len],
    ];
    for (idx, v) in (0..seq_len).enumerate() {
        let p = v as i32;
        axes[0][idx] = p;
        axes[1][idx] = p;
        axes[2][idx] = p;
    }

    let write_frame =
        |axes: &mut [Vec<i32>; 3], frame: &RawImageGroup, base: i32, frame_end: usize| {
            let (t_bs, t_be, t_gi) = frame.thumbnail;
            let slices = &frame.slices;
            let im_start_pos = t_bs.saturating_sub(1);
            let halo_lo = (base - 1).max(0);
            let n_thumb = t_be.saturating_sub(t_bs);
            let [t_vh, t_vw] = target_sizes.get(t_gi).copied().unwrap_or([0, 0]);
            let (llm_th, llm_tw) = compute_llm_grid(n_thumb, t_vh, t_vw);

            let (_rows, cols, llm_sh, llm_sw, canvas_h, canvas_w) = if !slices.is_empty() {
                let mut cols = slices.len();
                for k in 0..slices.len().saturating_sub(1) {
                    if slices[k + 1].0.saturating_sub(slices[k].1) > 2 {
                        cols = k + 1;
                        break;
                    }
                }
                let mut rows = slices.len().checked_div(cols).unwrap_or(1);
                if rows * cols != slices.len() {
                    rows = 1;
                    cols = slices.len();
                }
                let (s0_bs, s0_be, s0_gi) = slices[0];
                let [s0_vh, s0_vw] = target_sizes.get(s0_gi).copied().unwrap_or([0, 0]);
                let (sh, sw) = compute_llm_grid(s0_be.saturating_sub(s0_bs), s0_vh, s0_vw);
                (rows, cols, sh, sw, rows * sh, cols * sw)
            } else {
                (0, 0, 0, 0, llm_th.max(1), llm_tw.max(1))
            };

            // Base coat.
            for p in im_start_pos..frame_end {
                axes[0][p] = base;
                axes[1][p] = base;
                axes[2][p] = base;
            }
            // <image> halo.
            if im_start_pos < frame_end {
                axes[1][im_start_pos] = halo_lo;
                axes[2][im_start_pos] = halo_lo;
            }
            // </image> halo.
            if t_be < frame_end {
                axes[1][t_be] = base + canvas_h as i32;
                axes[2][t_be] = base + canvas_w as i32;
            }
            // Thumbnail tokens.
            if llm_th > 0 && llm_tw > 0 && llm_th * llm_tw == n_thumb {
                let (h_c, w_c) = if !slices.is_empty() && canvas_h > 0 && canvas_w > 0 {
                    (
                        linspace_round_long(canvas_h - 1, llm_th),
                        linspace_round_long(canvas_w - 1, llm_tw),
                    )
                } else {
                    (
                        (0..llm_th).map(|i| i as i32).collect(),
                        (0..llm_tw).map(|i| i as i32).collect(),
                    )
                };
                for (r, &hc) in h_c.iter().enumerate() {
                    for (c, &wc) in w_c.iter().enumerate() {
                        let p = t_bs + r * llm_tw + c;
                        if p < seq_len {
                            axes[0][p] = base;
                            axes[1][p] = base + hc;
                            axes[2][p] = base + wc;
                        }
                    }
                }
            } else {
                for offset in 0..n_thumb {
                    let p = t_bs + offset;
                    if p < seq_len {
                        let val = base + offset as i32;
                        axes[0][p] = val;
                        axes[1][p] = val;
                        axes[2][p] = val;
                    }
                }
            }

            // Slices + <slice> / </slice>.
            for (k, &(s_bs, s_be, s_gi)) in slices.iter().enumerate() {
                let n_s = s_be.saturating_sub(s_bs);
                let [s_vh, s_vw] = target_sizes.get(s_gi).copied().unwrap_or([0, 0]);
                let (sh_k, sw_k) = compute_llm_grid(n_s, s_vh, s_vw);
                let gr = k / cols;
                let gc = k % cols;
                let h_off = (gr * llm_sh) as i32;
                let w_off = (gc * llm_sw) as i32;

                let ss_pos = s_bs.saturating_sub(1);
                if ss_pos >= im_start_pos && ss_pos < frame_end {
                    axes[1][ss_pos] = base + h_off;
                    axes[2][ss_pos] = base + w_off;
                }
                let (end_h, end_w) = if sh_k > 0 && sw_k > 0 {
                    (h_off + sh_k as i32 - 1, w_off + sw_k as i32 - 1)
                } else {
                    (h_off, w_off)
                };
                if s_be < frame_end {
                    axes[1][s_be] = base + end_h;
                    axes[2][s_be] = base + end_w;
                }
                if sh_k > 0 && sw_k > 0 && sh_k * sw_k == n_s {
                    for r in 0..sh_k {
                        for c in 0..sw_k {
                            let p = s_bs + r * sw_k + c;
                            if p < seq_len {
                                axes[0][p] = base;
                                axes[1][p] = base + h_off + r as i32;
                                axes[2][p] = base + w_off + c as i32;
                            }
                        }
                    }
                } else {
                    for offset in 0..n_s {
                        let p = s_bs + offset;
                        if p < seq_len {
                            let val = base + offset as i32;
                            axes[0][p] = val;
                            axes[1][p] = val;
                            axes[2][p] = val;
                        }
                    }
                }
            }

            // Row-separator newlines between slice rows.
            if !slices.is_empty() {
                for k in 0..slices.len().saturating_sub(1) {
                    let gap_s = slices[k].1;
                    let gap_e = slices[k + 1].0;
                    if gap_e.saturating_sub(gap_s) <= 2 {
                        continue;
                    }
                    let row_ended = k / cols;
                    let boundary_h = ((row_ended + 1) * llm_sh) as i32 - 1;
                    let right_edge_w = (cols * llm_sw) as i32;
                    for nl_pos in (gap_s + 1)..gap_e.saturating_sub(1) {
                        if nl_pos < seq_len {
                            axes[1][nl_pos] = base + boundary_h;
                            axes[2][nl_pos] = base + right_edge_w;
                        }
                    }
                }
            }

            base + canvas_h.max(canvas_w) as i32 + 1
        };

    let mut pos = start_pos;
    let mut cursor = 0usize;
    for frames in &merged_groups {
        let first = &frames[0];
        let last = &frames[frames.len() - 1];
        let group_start = first.thumbnail.0.saturating_sub(1);
        let group_end = group_end_pos(last);

        if group_start > cursor {
            for p in cursor..group_start {
                let v = pos + (p - cursor) as i32;
                axes[0][p] = v;
                axes[1][p] = v;
                axes[2][p] = v;
            }
            pos += (group_start - cursor) as i32;
        }

        if frames.len() == 1 {
            pos = write_frame(&mut axes, first, pos, group_end);
        } else {
            let mut frame_cursor = group_start;
            for vf in frames {
                let im_start_pos = vf.thumbnail.0.saturating_sub(1);
                if im_start_pos > frame_cursor {
                    for p in frame_cursor..im_start_pos {
                        let v = pos + (p - frame_cursor) as i32;
                        axes[0][p] = v;
                        axes[1][p] = v;
                        axes[2][p] = v;
                    }
                    pos += (im_start_pos - frame_cursor) as i32 + 1;
                }
                let mut f_end = vf.slices.last().map_or(vf.thumbnail.1, |s| s.1);
                while f_end < group_end && is_structural(input_ids[f_end]) {
                    f_end += 1;
                }
                f_end = f_end.min(group_end);
                pos = write_frame(&mut axes, vf, pos, f_end);
                frame_cursor = f_end;
            }
            if frame_cursor < group_end {
                for p in frame_cursor..group_end {
                    let v = pos + (p - frame_cursor) as i32;
                    axes[0][p] = v;
                    axes[1][p] = v;
                    axes[2][p] = v;
                }
                pos += (group_end - frame_cursor) as i32;
            }
        }
        cursor = group_end;
    }

    if cursor < seq_len {
        for p in cursor..seq_len {
            let v = pos + (p - cursor) as i32;
            axes[0][p] = v;
            axes[1][p] = v;
            axes[2][p] = v;
        }
    }

    let max_pos = axes
        .iter()
        .flat_map(|a| a.iter())
        .copied()
        .max()
        .unwrap_or(-1);
    let mut positions = Vec::with_capacity(3 * seq_len);
    positions.extend_from_slice(&axes[0]);
    positions.extend_from_slice(&axes[1]);
    positions.extend_from_slice(&axes[2]);
    MropePositions {
        positions,
        len: seq_len,
        next_position: max_pos + 1,
    }
}

// ---------------------------------------------------------------------------
// Incremental (streaming / duplex) canvas positions (`mrope_canvas.py`)
// ---------------------------------------------------------------------------

/// Structural description of one image group in the duplex feed stream:
/// `<image> thumb*n_thumb </image> [<slice> tok*n_slice </slice>]*cols [row_sep]...`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CanvasImageSpec {
    /// Number of thumbnail visual tokens.
    pub thumb_tokens: usize,
    /// Thumbnail LLM grid `(height, width)`.
    pub thumb_grid: (usize, usize),
    /// Slice grid rows (`0` when no slices).
    pub rows: usize,
    /// Slice grid columns (`0` when no slices).
    pub cols: usize,
    /// Number of visual tokens per slice.
    pub slice_tokens: usize,
    /// Per-slice LLM grid `(height, width)`.
    pub slice_grid: (usize, usize),
    /// Number of `\n` tokens separating slice rows.
    pub row_sep_len: usize,
}

impl CanvasImageSpec {
    /// Total number of HD slices (`rows * cols`).
    pub fn num_slices(&self) -> usize {
        self.rows * self.cols
    }

    /// Total token length of the image group including structural markers.
    pub fn num_tokens(&self) -> usize {
        let mut n = 1 + self.thumb_tokens + 1;
        let slices = self.num_slices();
        if slices > 0 {
            n += slices * (1 + self.slice_tokens + 1);
            n += self.rows.saturating_sub(1) * self.row_sep_len;
        }
        n
    }

    /// Build a [`CanvasImageSpec`] from encoded per-slice features and ViT `target_sizes`.
    pub fn from_slice_features(
        slice_features: &[Array],
        target_sizes: &[[usize; 2]],
        rows: usize,
        cols: usize,
        emit_row_sep: bool,
    ) -> Result<Self, Exception> {
        if slice_features.is_empty() || target_sizes.is_empty() {
            return Err(Exception::custom(
                "CanvasImageSpec requires at least one thumbnail feature and target size",
            ));
        }
        if slice_features.len() != target_sizes.len() {
            return Err(Exception::custom(format!(
                "CanvasImageSpec slice count mismatch: {} features vs {} target_sizes",
                slice_features.len(),
                target_sizes.len()
            )));
        }
        let thumb_tokens = slice_features[0].dim(0) as usize;
        let thumb_grid = compute_llm_grid(thumb_tokens, target_sizes[0][0], target_sizes[0][1]);
        let extra = slice_features.len() - 1;
        if extra > 0 && rows > 0 && cols > 0 {
            if rows * cols != extra {
                return Err(Exception::custom(format!(
                    "CanvasImageSpec slice grid {rows}x{cols} does not match {extra} slices"
                )));
            }
            let slice_tokens = slice_features[1].dim(0) as usize;
            let slice_grid = compute_llm_grid(slice_tokens, target_sizes[1][0], target_sizes[1][1]);
            Ok(Self {
                thumb_tokens,
                thumb_grid,
                rows,
                cols,
                slice_tokens,
                slice_grid,
                row_sep_len: usize::from(emit_row_sep),
            })
        } else {
            Ok(Self {
                thumb_tokens,
                thumb_grid,
                rows: 0,
                cols: 0,
                slice_tokens: 0,
                slice_grid: (0, 0),
                row_sep_len: 0,
            })
        }
    }
}

/// Forward-only 3-D Canvas M-RoPE position emitter for incremental duplex feeds.
///
/// Mirrors `mrope_canvas.CanvasStreamPositions`: text advances the shared T/H/W
/// cursor by `length`, while an image group consumes only
/// `max(canvas_H, canvas_W) + 1`.
#[derive(Debug, Clone, Default)]
pub struct CanvasStreamPositions {
    pos: i32,
    text_pos: i32,
}

impl CanvasStreamPositions {
    /// Create a fresh position cursor starting at `(pos = 0, text_pos = 0)`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Reset both cursors back to zero for a new session.
    pub fn reset(&mut self) {
        self.pos = 0;
        self.text_pos = 0;
    }

    /// Current shared T/H/W canvas cursor.
    pub fn pos(&self) -> i32 {
        self.pos
    }

    /// Current linear token cursor (advances by 1 per token including image tokens).
    pub fn text_pos(&self) -> i32 {
        self.text_pos
    }

    /// Snapshot `(pos, text_pos)`.
    pub fn state(&self) -> (i32, i32) {
        (self.pos, self.text_pos)
    }

    /// Restore `(pos, text_pos)` from a previous [`Self::state`] snapshot.
    pub fn load_state(&mut self, pos: i32, text_pos: i32) {
        self.pos = pos;
        self.text_pos = text_pos;
    }

    /// Emit sequential 1-D positions (`T = H = W`) for `length` text or audio tokens.
    pub fn text(&mut self, length: usize) -> MropePositions {
        if length == 0 {
            return MropePositions {
                positions: Vec::new(),
                len: 0,
                next_position: self.pos,
            };
        }
        let mut positions = Vec::with_capacity(3 * length);
        for _ in 0..3 {
            for i in 0..length {
                positions.push(self.pos + i as i32);
            }
        }
        self.pos += length as i32;
        self.text_pos += length as i32;
        MropePositions {
            positions,
            len: length,
            next_position: self.pos,
        }
    }

    /// Emit `[3, spec.num_tokens()]` Canvas 3-D M-RoPE positions for one image group.
    pub fn image(&mut self, spec: &CanvasImageSpec) -> Result<MropePositions, Exception> {
        let total = spec.num_tokens();
        let base = self.pos;
        let halo_lo = (base - 1).max(0);
        let (llm_th, llm_tw) = spec.thumb_grid;
        let (rows, cols) = (spec.rows, spec.cols);
        let (sh, sw) = spec.slice_grid;
        let has_slices = spec.num_slices() > 0;

        let (canvas_h, canvas_w) = if has_slices {
            (rows * sh, cols * sw)
        } else {
            (llm_th.max(1), llm_tw.max(1))
        };

        let mut axes = [vec![base; total], vec![base; total], vec![base; total]];

        let mut cur = 0usize;
        // <image> halo
        axes[1][cur] = halo_lo;
        axes[2][cur] = halo_lo;
        cur += 1;

        // Thumbnail visual tokens
        let n_thumb = spec.thumb_tokens;
        if llm_th > 0 && llm_tw > 0 && llm_th * llm_tw == n_thumb {
            let (h_c, w_c) = if has_slices && canvas_h > 0 && canvas_w > 0 {
                (
                    linspace_round_long(canvas_h - 1, llm_th),
                    linspace_round_long(canvas_w - 1, llm_tw),
                )
            } else {
                (
                    (0..llm_th).map(|i| i as i32).collect(),
                    (0..llm_tw).map(|i| i as i32).collect(),
                )
            };
            for (r, &hc) in h_c.iter().enumerate() {
                for (c, &wc) in w_c.iter().enumerate() {
                    let p = cur + r * llm_tw + c;
                    axes[1][p] = base + hc;
                    axes[2][p] = base + wc;
                }
            }
        } else {
            for offset in 0..n_thumb {
                let val = base + offset as i32;
                axes[0][cur + offset] = val;
                axes[1][cur + offset] = val;
                axes[2][cur + offset] = val;
            }
        }
        cur += n_thumb;

        // </image> halo
        axes[1][cur] = base + canvas_h as i32;
        axes[2][cur] = base + canvas_w as i32;
        cur += 1;

        // Slice blocks + optional row separators
        if has_slices {
            let n_s = spec.slice_tokens;
            for k in 0..spec.num_slices() {
                let gr = k / cols;
                let gc = k % cols;
                let h_off = (gr * sh) as i32;
                let w_off = (gc * sw) as i32;

                // <slice>
                axes[1][cur] = base + h_off;
                axes[2][cur] = base + w_off;
                cur += 1;

                if sh > 0 && sw > 0 && sh * sw == n_s {
                    for r in 0..sh {
                        for c in 0..sw {
                            let p = cur + r * sw + c;
                            axes[1][p] = base + h_off + r as i32;
                            axes[2][p] = base + w_off + c as i32;
                        }
                    }
                } else {
                    for offset in 0..n_s {
                        let val = base + offset as i32;
                        axes[0][cur + offset] = val;
                        axes[1][cur + offset] = val;
                        axes[2][cur + offset] = val;
                    }
                }
                cur += n_s;

                // </slice>
                if sh > 0 && sw > 0 {
                    axes[1][cur] = base + h_off + sh as i32 - 1;
                    axes[2][cur] = base + w_off + sw as i32 - 1;
                } else {
                    axes[1][cur] = base + h_off;
                    axes[2][cur] = base + w_off;
                }
                cur += 1;

                let is_row_end = gc == cols - 1;
                if is_row_end && gr + 1 < rows && spec.row_sep_len > 0 {
                    let boundary_h = ((gr + 1) * sh) as i32 - 1;
                    let right_edge_w = (cols * sw) as i32;
                    for j in 0..spec.row_sep_len {
                        axes[1][cur + j] = base + boundary_h;
                        axes[2][cur + j] = base + right_edge_w;
                    }
                    cur += spec.row_sep_len;
                }
            }
        }

        if cur != total {
            return Err(Exception::custom(format!(
                "CanvasStreamPositions::image wrote {cur} of {total} tokens"
            )));
        }
        self.pos = base + canvas_h.max(canvas_w) as i32 + 1;
        self.text_pos += total as i32;

        let mut positions = Vec::with_capacity(3 * total);
        positions.extend_from_slice(&axes[0]);
        positions.extend_from_slice(&axes[1]);
        positions.extend_from_slice(&axes[2]);
        Ok(MropePositions {
            positions,
            len: total,
            next_position: self.pos,
        })
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_data::minicpm_image::preprocess_minicpm_image;

    fn tiny_mm_config() -> MiniCpmOMultimodalConfig {
        MiniCpmOMultimodalConfig {
            vision: MiniCpmOVisionConfig {
                hidden_size: 16,
                intermediate_size: 32,
                num_hidden_layers: 3,
                num_attention_heads: 4,
                num_channels: 3,
                image_size: 56,
                patch_size: 14,
                layer_norm_eps: 1e-6,
                insert_layer_id: 0,
                window_kernel_size: [2, 2],
            },
            llm_hidden_size: 24,
            drop_vision_last_layer: true,
            downsample_mode: "16x".to_string(),
            merge_kernel_size: [2, 2],
            merger_times: 1,
            mrope_mode: "canvas".to_string(),
        }
    }

    #[test]
    fn vision_model_16x_downsample_and_merge_shapes() {
        let cfg = tiny_mm_config();
        assert_eq!(cfg.active_vision_layers(), 2);
        let model = MiniCpmOVisionModel::new(cfg, Dtype::Float32).expect("build model");
        let img = image::RgbImage::from_pixel(56, 112, image::Rgb([120, 40, 200]));
        let img_cfg = MiniCpmImageConfig {
            patch_size: 14,
            scale_resolution: 112,
            max_slice_nums: 1,
            size_divisor: 56,
            ..MiniCpmImageConfig::default()
        };
        let proc = preprocess_minicpm_image(&img, &img_cfg, None).expect("preprocess");
        // 56x112 with scale_resolution=112, allow_upscale=true -> 56x168 (divisible by 56) -> [12, 4] patches.
        assert_eq!(proc.patches[0].target_size, [12, 4]);
        let feats = model.encode_images(&[proc]).expect("encode");
        assert_eq!(feats.len(), 1);
        // [12, 4] patches -> vit_merger -> [6, 2] -> resampler -> [3, 1] = 3 tokens of dim 24.
        assert_eq!(feats[0].shape(), &[3, 24]);
        let vals = feats[0].as_slice::<f32>();
        assert!(vals.iter().all(|v| v.is_finite()));

        // Scatter into a [1, 5, 24] text embedding at bound (1, 4).
        let text = ops::zeros(&[1, 5, 24], Dtype::Float32);
        let merged = merge_minicpmo_vision_features(&text, &feats, &[(1, 4)]).expect("merge");
        assert_eq!(merged.shape(), &[1, 5, 24]);
    }

    #[test]
    fn canvas_mrope_matches_reference_single_thumbnail_and_sliced_and_video() {
        let ids = MiniCpmSpecialTokenIds {
            im_start_id: 100,
            im_end_id: 101,
            slice_start_id: 102,
            slice_end_id: 103,
            newline_id: Some(10),
            audio_start_id: Some(200),
            audio_end_id: Some(201),
            tts_bos_id: Some(300),
            tts_eos_id: Some(301),
        };
        fn row(pos: &MropePositions, d: usize) -> &[i32] {
            &pos.positions[d * pos.len..(d + 1) * pos.len]
        }

        // 1. Single 2x2 thumbnail: [text, <image>, v0, v1, v2, v3, </image>, text]
        let input = vec![5, 100, 1, 1, 1, 1, 101, 6];
        let pos = compute_canvas_rope_index(&input, &[(2, 6)], &[[8, 8]], ids, 0);
        // Text token 0 -> (0,0,0), base=1, halo_lo=0, <image>=(1,0,0), </image>=(1,3,3)
        assert_eq!(row(&pos, 0), &[0, 1, 1, 1, 1, 1, 1, 4]);
        assert_eq!(row(&pos, 1), &[0, 0, 1, 1, 2, 2, 3, 4]);
        assert_eq!(row(&pos, 2), &[0, 0, 1, 2, 1, 2, 3, 4]);
        assert_eq!(pos.next_position, 5);

        // 2. Thumbnail (2x2) + 2x2 slices (each 2x2) with \n row separator.
        let mut sliced = vec![5, 100, 1, 1, 1, 1, 101]; // 0..7
        sliced.extend([102, 1, 1, 1, 1, 103]); // slice 0: 7..13 (bound 8..12)
        sliced.extend([102, 1, 1, 1, 1, 103]); // slice 1: 13..19 (bound 14..18)
        sliced.push(10); // \n at 19
        sliced.extend([102, 1, 1, 1, 1, 103]); // slice 2: 20..26 (bound 21..25)
        sliced.extend([102, 1, 1, 1, 1, 103]); // slice 3: 26..32 (bound 27..31)
        sliced.push(6); // trailing text at 32
        let bounds = find_image_bounds(&sliced, 100, 101, 102, 103);
        assert_eq!(bounds, vec![(2, 6), (8, 12), (14, 18), (21, 25), (27, 31)]);
        let ts = vec![[8, 8]; 5];
        let pos2 = compute_canvas_rope_index(&sliced, &bounds, &ts, ids, 0);
        // canvas is 4x4 starting at base=1.
        // Thumbnail spans [0,3] -> [1,4] on H and W.
        assert_eq!(row(&pos2, 1)[2..6], [1, 1, 4, 4]);
        assert_eq!(row(&pos2, 2)[2..6], [1, 4, 1, 4]);
        // </image> at 6 -> (1, 1+4, 1+4) = (1, 5, 5).
        assert_eq!(
            (row(&pos2, 0)[6], row(&pos2, 1)[6], row(&pos2, 2)[6]),
            (1, 5, 5)
        );
        // Row separator \n at 19 -> boundary_h = 1 (row 0 ends at 1), right_edge_w = 4 -> (1, 2, 5).
        assert_eq!(
            (row(&pos2, 0)[19], row(&pos2, 1)[19], row(&pos2, 2)[19]),
            (1, 2, 5)
        );
        // Trailing text at 32 starts at base + max(4,4) + 1 = 6.
        assert_eq!(
            (row(&pos2, 0)[32], row(&pos2, 1)[32], row(&pos2, 2)[32]),
            (6, 6, 6)
        );
        assert_eq!(pos2.next_position, 7);

        // 3. Tightly-adjacent 2-frame video group: <image>v0</image>\n<image>v1</image>
        let vid = vec![100, 1, 1, 1, 1, 101, 10, 100, 1, 1, 1, 1, 101];
        let vbounds = find_image_bounds(&vid, 100, 101, 102, 103);
        let vpos = compute_canvas_rope_index(&vid, &vbounds, &[[8, 8], [8, 8]], ids, 0);
        // Frame 0: base=0, canvas 2x2, ends at 6 -> next pos=3
        // Gap \n at 6: (3, 3, 3), buffer +1 -> frame 1 base=5
        assert_eq!(
            (row(&vpos, 0)[6], row(&vpos, 1)[6], row(&vpos, 2)[6]),
            (3, 3, 3)
        );
        assert_eq!(row(&vpos, 0)[7], 5);
        assert_eq!(row(&vpos, 1)[7], 4); // halo_lo = 5 - 1
        assert_eq!(vpos.next_position, 8);
    }

    #[test]
    fn compute_llm_grid_handles_4x_16x_and_fallback() {
        assert_eq!(compute_llm_grid(64, 32, 32), (8, 8));
        assert_eq!(compute_llm_grid(256, 32, 32), (16, 16));
        assert_eq!(compute_llm_grid(32, 32, 16), (8, 4));
        assert_eq!(compute_llm_grid(0, 8, 8), (0, 0));
    }

    #[test]
    fn audio_bounds_and_stream_audio_merge_scatter_across_chunks() {
        let ids = MiniCpmSpecialTokenIds {
            im_start_id: 100,
            im_end_id: 101,
            slice_start_id: 102,
            slice_end_id: 103,
            newline_id: Some(10),
            audio_start_id: Some(200),
            audio_end_id: Some(201),
            tts_bos_id: Some(300),
            tts_eos_id: Some(301),
        };
        // [text, <as>, u, u, <ae>, <as>, u, u, u, <ae>, text]
        let input = vec![5, 200, 1, 1, 201, 200, 1, 1, 1, 201, 6];
        let bounds = ids.audio_bounds(&input);
        assert_eq!(bounds, vec![(2, 4), (6, 9)]);

        let text = ops::zeros(&[1, 11, 4], Dtype::Float32);
        let clip_vals: Vec<f32> = (0..20).map(|i| i as f32 + 1.0).collect();
        let clip = Array::from_f32_slice(&clip_vals, &[5, 4]);
        let merged = merge_minicpmo_stream_audio_features(&text, &[clip], &bounds).expect("merge");
        merged.eval();
        let got = merged.as_slice::<f32>();
        assert_eq!(merged.shape(), &[1, 11, 4]);
        // Position 2 gets row 0 ([1, 2, 3, 4]), position 6 gets row 2 ([9, 10, 11, 12]).
        assert_eq!(&got[2 * 4..3 * 4], &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(&got[6 * 4..7 * 4], &[9.0, 10.0, 11.0, 12.0]);
        assert_eq!(&got[0..4], &[0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn canvas_stream_positions_matches_offline_canvas_rope_index() {
        let ids = MiniCpmSpecialTokenIds {
            im_start_id: 100,
            im_end_id: 101,
            slice_start_id: 102,
            slice_end_id: 103,
            newline_id: Some(10),
            audio_start_id: Some(200),
            audio_end_id: Some(201),
            tts_bos_id: Some(300),
            tts_eos_id: Some(301),
        };
        let concat = |blocks: &[MropePositions]| -> [Vec<i32>; 3] {
            let mut out = [Vec::new(), Vec::new(), Vec::new()];
            for b in blocks {
                for (d, row) in out.iter_mut().enumerate() {
                    row.extend_from_slice(&b.positions[d * b.len..(d + 1) * b.len]);
                }
            }
            out
        };
        let row = |pos: &MropePositions, d: usize| -> Vec<i32> {
            pos.positions[d * pos.len..(d + 1) * pos.len].to_vec()
        };

        // (a) text + single 2x2 thumbnail + text
        let input = vec![5, 100, 1, 1, 1, 1, 101, 6];
        let offline = compute_canvas_rope_index(&input, &[(2, 6)], &[[8, 8]], ids, 0);
        let mut stream = CanvasStreamPositions::new();
        let b0 = stream.text(1);
        let spec = CanvasImageSpec {
            thumb_tokens: 4,
            thumb_grid: (2, 2),
            rows: 0,
            cols: 0,
            slice_tokens: 0,
            slice_grid: (0, 0),
            row_sep_len: 0,
        };
        let b1 = stream.image(&spec).expect("thumb stream");
        let b2 = stream.text(1);
        let streamed = concat(&[b0, b1, b2]);
        for (d, axis) in streamed.iter().enumerate() {
            assert_eq!(axis, &row(&offline, d), "thumb axis {d}");
        }
        assert_eq!(stream.pos(), offline.next_position);
        assert_eq!(stream.text_pos() as usize, input.len());

        // (b) text + thumbnail (2x2) + 2x2 slices (2x2 each) with \n row separator + text
        let mut sliced = vec![5, 100, 1, 1, 1, 1, 101];
        sliced.extend([102, 1, 1, 1, 1, 103]);
        sliced.extend([102, 1, 1, 1, 1, 103]);
        sliced.push(10);
        sliced.extend([102, 1, 1, 1, 1, 103]);
        sliced.extend([102, 1, 1, 1, 1, 103]);
        sliced.push(6);
        let bounds = find_image_bounds(&sliced, 100, 101, 102, 103);
        let offline2 = compute_canvas_rope_index(&sliced, &bounds, &[[8, 8]; 5], ids, 0);
        stream.reset();
        assert_eq!(stream.state(), (0, 0));
        let s0 = stream.text(1);
        let sliced_spec = CanvasImageSpec {
            thumb_tokens: 4,
            thumb_grid: (2, 2),
            rows: 2,
            cols: 2,
            slice_tokens: 4,
            slice_grid: (2, 2),
            row_sep_len: 1,
        };
        assert_eq!(sliced_spec.num_tokens(), 31);
        let s1 = stream.image(&sliced_spec).expect("sliced stream");
        let saved = stream.state();
        let _discard = stream.text(9);
        stream.load_state(saved.0, saved.1);
        let s2 = stream.text(1);
        let streamed2 = concat(&[s0, s1, s2]);
        for (d, axis) in streamed2.iter().enumerate() {
            assert_eq!(axis, &row(&offline2, d), "sliced axis {d}");
        }
        assert_eq!(stream.pos(), offline2.next_position);
        assert_eq!(stream.text_pos() as usize, sliced.len());

        // (c) from_slice_features helper
        let dummy = [
            ops::zeros(&[4, 8], Dtype::Float32),
            ops::zeros(&[4, 8], Dtype::Float32),
            ops::zeros(&[4, 8], Dtype::Float32),
        ];
        let built =
            CanvasImageSpec::from_slice_features(&dummy, &[[8, 8], [8, 8], [8, 8]], 1, 2, true)
                .expect("from_slice_features");
        assert_eq!(built.num_slices(), 2);
        assert_eq!(built.num_tokens(), 6 + 2 * 6);
    }
}
