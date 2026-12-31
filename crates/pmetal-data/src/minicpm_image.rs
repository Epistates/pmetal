//! Image preprocessing and slice placeholder expansion for MiniCPM-o 5.5
//! (`MiniCPMVImageProcessor` from `processing_minicpmo.py`).
//!
//! Splits high-resolution images into a global thumbnail plus up to
//! `max_slice_nums` aspect-preserving crops sized to multiples of
//! `size_divisor` (`patch_size * 4 = 56` for version >= 4.6 so both 2×2
//! spatial merges in the vision stack divide evenly), resamples with
//! Pillow-exact bicubic filtering, normalizes pixels to `[-1, 1]`, and
//! builds the `<image>...</image>` / `<slice>...</slice>` placeholder text.

use std::path::Path;

use image::RgbImage;
use serde::Deserialize;

use crate::pillow_resample::{self, ResampleFilter};
use crate::qwen_vl_processing::MediaError;

fn default_patch_size() -> usize {
    14
}
fn default_max_slice_nums() -> usize {
    9
}
fn default_scale_resolution() -> usize {
    448
}
fn default_use_image_id() -> bool {
    true
}
fn default_slice_mode() -> bool {
    true
}
fn default_downsample_mode() -> String {
    "16x".to_string()
}
fn default_norm() -> [f32; 3] {
    [0.5, 0.5, 0.5]
}
fn default_version() -> f64 {
    5.0
}
fn default_im_start() -> String {
    "<image>".to_string()
}
fn default_im_end() -> String {
    "</image>".to_string()
}
fn default_slice_start() -> String {
    "<slice>".to_string()
}
fn default_slice_end() -> String {
    "</slice>".to_string()
}
fn default_unk() -> String {
    "<unk>".to_string()
}
fn default_im_id_start() -> String {
    "<image_id>".to_string()
}
fn default_im_id_end() -> String {
    "</image_id>".to_string()
}

/// Configuration for MiniCPM-o 5.5 image slicing and normalization.
#[derive(Debug, Clone, Deserialize)]
pub struct MiniCpmImageConfig {
    /// Vision patch side in pixels (`14`).
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    /// Maximum number of detail slices per image (`9`).
    #[serde(default = "default_max_slice_nums")]
    pub max_slice_nums: usize,
    /// Target edge scale for thumbnail and per-slice resolution (`448`).
    #[serde(default = "default_scale_resolution")]
    pub scale_resolution: usize,
    /// Minimum pixel divisor for resized slices (upgraded to `patch_size * 4` when `version >= 4.6`).
    #[serde(default)]
    pub size_divisor: usize,
    /// Whether to prepend `<image_id>{idx}</image_id>` before each image.
    #[serde(default = "default_use_image_id")]
    pub use_image_id: bool,
    /// Whether to split large images into a thumbnail plus detail slices.
    #[serde(default = "default_slice_mode")]
    pub slice_mode: bool,
    /// Downsampling ratio (`"16x"` for two 2×2 merges, `"4x"` for one).
    #[serde(default = "default_downsample_mode")]
    pub downsample_mode: String,
    /// Per-channel RGB normalization mean (`[0.5, 0.5, 0.5]`).
    #[serde(default = "default_norm")]
    pub norm_mean: [f32; 3],
    /// Per-channel RGB normalization std (`[0.5, 0.5, 0.5]`).
    #[serde(default = "default_norm")]
    pub norm_std: [f32; 3],
    /// Processor format version (`5.0` for MiniCPM-o 5.5).
    #[serde(default = "default_version")]
    pub version: f64,
    /// Image start marker token.
    #[serde(default = "default_im_start")]
    pub im_start: String,
    /// Image end marker token.
    #[serde(default = "default_im_end")]
    pub im_end: String,
    /// Slice start marker token.
    #[serde(default = "default_slice_start")]
    pub slice_start: String,
    /// Slice end marker token.
    #[serde(default = "default_slice_end")]
    pub slice_end: String,
    /// Placeholder token repeated per visual feature.
    #[serde(default = "default_unk")]
    pub unk: String,
    /// Image ID opening marker token.
    #[serde(default = "default_im_id_start")]
    pub im_id_start: String,
    /// Image ID closing marker token.
    #[serde(default = "default_im_id_end")]
    pub im_id_end: String,
}

impl Default for MiniCpmImageConfig {
    fn default() -> Self {
        Self {
            patch_size: default_patch_size(),
            max_slice_nums: default_max_slice_nums(),
            scale_resolution: default_scale_resolution(),
            size_divisor: default_patch_size() * 4,
            use_image_id: default_use_image_id(),
            slice_mode: default_slice_mode(),
            downsample_mode: default_downsample_mode(),
            norm_mean: default_norm(),
            norm_std: default_norm(),
            version: default_version(),
            im_start: default_im_start(),
            im_end: default_im_end(),
            slice_start: default_slice_start(),
            slice_end: default_slice_end(),
            unk: default_unk(),
            im_id_start: default_im_id_start(),
            im_id_end: default_im_id_end(),
        }
    }
}

impl MiniCpmImageConfig {
    /// Load image processor settings from `preprocessor_config.json`, falling
    /// back to `config.json` (`slice_config` / `vision_config`) when absent.
    pub fn from_model_dir(model_dir: &Path) -> Result<Self, MediaError> {
        let preproc = model_dir.join("preprocessor_config.json");
        let mut cfg = if preproc.is_file() {
            let text = std::fs::read_to_string(&preproc)
                .map_err(|e| MediaError::Config(format!("{}: {e}", preproc.display())))?;
            serde_json::from_str::<Self>(&text)
                .map_err(|e| MediaError::Config(format!("preprocessor_config.json: {e}")))?
        } else {
            let mut cfg = Self::default();
            let config_path = model_dir.join("config.json");
            if config_path.is_file() {
                let text = std::fs::read_to_string(&config_path)
                    .map_err(|e| MediaError::Config(format!("{}: {e}", config_path.display())))?;
                let root: serde_json::Value = serde_json::from_str(&text)
                    .map_err(|e| MediaError::Config(format!("config.json: {e}")))?;
                if let Some(slice) = root.get("slice_config") {
                    if let Some(p) = slice.get("patch_size").and_then(serde_json::Value::as_u64) {
                        cfg.patch_size = p as usize;
                    }
                    if let Some(m) = slice
                        .get("max_slice_nums")
                        .and_then(serde_json::Value::as_u64)
                    {
                        cfg.max_slice_nums = m as usize;
                    }
                    if let Some(s) = slice
                        .get("scale_resolution")
                        .and_then(serde_json::Value::as_u64)
                    {
                        cfg.scale_resolution = s as usize;
                    }
                }
                if let Some(mode) = root
                    .get("downsample_mode")
                    .and_then(serde_json::Value::as_str)
                {
                    cfg.downsample_mode = mode.to_string();
                }
                if let Some(use_id) = root
                    .get("use_image_id")
                    .and_then(serde_json::Value::as_bool)
                {
                    cfg.use_image_id = use_id;
                }
                if let Some(sm) = root.get("slice_mode").and_then(serde_json::Value::as_bool) {
                    cfg.slice_mode = sm;
                }
            }
            cfg
        };
        cfg.finalize()?;
        Ok(cfg)
    }

    /// Normalize derived fields (`size_divisor`) and validate dimensions.
    pub fn finalize(&mut self) -> Result<(), MediaError> {
        if self.patch_size == 0 {
            return Err(MediaError::Config(
                "MiniCPM image patch_size must be positive".into(),
            ));
        }
        if self.scale_resolution == 0 {
            return Err(MediaError::Config(
                "MiniCPM image scale_resolution must be positive".into(),
            ));
        }
        if self.size_divisor == 0 {
            self.size_divisor = self.patch_size;
        }
        if self.version >= 4.6 {
            self.size_divisor = self.size_divisor.max(self.patch_size * 4);
        }
        Ok(())
    }

    /// Effective spatial pixel divisor enforced on every thumbnail and slice.
    pub fn effective_size_divisor(&self) -> usize {
        let base = self.size_divisor.max(self.patch_size);
        if self.version >= 4.6 {
            base.max(self.patch_size * 4)
        } else {
            base
        }
    }

    /// Patch-count divisor from raw patches to LLM visual tokens (`16` or `4`).
    pub fn token_divisor(&self) -> usize {
        if self.downsample_mode == "4x" { 4 } else { 16 }
    }
}

/// One normalized slice (thumbnail or crop) in NHWC float32 layout.
#[derive(Debug, Clone)]
pub struct MiniCpmSlicePatch {
    /// Flattened RGB pixels normalized as `(pixel / 255.0 - mean) / std`,
    /// laid out `[height, width, 3]`.
    pub pixels_hwc: Vec<f32>,
    /// Pixel dimensions `(height, width)`.
    pub pixel_size: [usize; 2],
    /// Patch grid size `[patch_h, patch_w] = [height / patch_size, width / patch_size]`.
    pub target_size: [usize; 2],
}

/// Preprocessed MiniCPM-o image (thumbnail followed by row-major detail slices).
#[derive(Debug, Clone)]
pub struct MiniCpmProcessedImage {
    /// All image slices: index `0` is the global thumbnail; `1..` are row-major crops.
    pub patches: Vec<MiniCpmSlicePatch>,
    /// Slice grid `[cols, rows]` when the image was sliced, or `None`.
    pub grid: Option<[usize; 2]>,
    /// Visual token count emitted for the thumbnail.
    pub source_visual_tokens: usize,
    /// Visual token count emitted for each detail slice (`0` when not sliced).
    pub patch_visual_tokens: usize,
}

impl MiniCpmProcessedImage {
    /// Render the exact placeholder string expected in the tokenized prompt.
    pub fn placeholder(&self, image_idx: usize, cfg: &MiniCpmImageConfig) -> String {
        let mut out = String::new();
        if cfg.use_image_id {
            out.push_str(&cfg.im_id_start);
            out.push_str(&image_idx.to_string());
            out.push_str(&cfg.im_id_end);
        }
        out.push_str(&cfg.im_start);
        for _ in 0..self.source_visual_tokens {
            out.push_str(&cfg.unk);
        }
        out.push_str(&cfg.im_end);
        if cfg.slice_mode
            && let Some([cols, rows]) = self.grid
            && cols > 0
            && rows > 0
        {
            let slice_block: String = {
                let mut s = String::with_capacity(
                    cfg.slice_start.len()
                        + cfg.unk.len() * self.patch_visual_tokens
                        + cfg.slice_end.len(),
                );
                s.push_str(&cfg.slice_start);
                for _ in 0..self.patch_visual_tokens {
                    s.push_str(&cfg.unk);
                }
                s.push_str(&cfg.slice_end);
                s
            };
            for r in 0..rows {
                if r > 0 {
                    out.push('\n');
                }
                for _ in 0..cols {
                    out.push_str(&slice_block);
                }
            }
        }
        out
    }

    /// Total number of visual placeholder tokens across thumbnail and slices.
    pub fn total_visual_tokens(&self) -> usize {
        let num_slices = self.grid.map_or(0, |[c, r]| c * r);
        self.source_visual_tokens + num_slices * self.patch_visual_tokens
    }
}

/// Python-compatible round-half-to-even rounded to `usize`, clamped to `>= 1`.
fn ensure_divide(length: f64, divisor: usize) -> usize {
    let div = divisor.max(1) as f64;
    let rounded = (length / div).round_ties_even() as isize;
    (rounded.max(1) as usize) * divisor.max(1)
}

fn find_best_resize(
    original_size: (usize, usize),
    scale_resolution: usize,
    size_divisor: usize,
    allow_upscale: bool,
) -> (usize, usize) {
    let (mut width, mut height) = (original_size.0 as f64, original_size.1 as f64);
    let scale = scale_resolution as f64;
    if (width * height > scale * scale) || allow_upscale {
        let r = width / height.max(1.0);
        let h = (scale / r.sqrt()).floor();
        let w = (h * r).floor();
        height = h.max(1.0);
        width = w.max(1.0);
    }
    (
        ensure_divide(width, size_divisor),
        ensure_divide(height, size_divisor),
    )
}

fn get_refine_size(
    original_size: (usize, usize),
    grid: [usize; 2],
    scale_resolution: usize,
    size_divisor: usize,
    allow_upscale: bool,
) -> (usize, usize) {
    let [grid_x, grid_y] = grid;
    let refine_w = ensure_divide(original_size.0 as f64, grid_x) as f64;
    let refine_h = ensure_divide(original_size.1 as f64, grid_y) as f64;
    let cell_w = (refine_w / grid_x as f64).max(1.0);
    let cell_h = (refine_h / grid_y as f64).max(1.0);
    let (best_w, best_h) = find_best_resize(
        (
            cell_w.round_ties_even() as usize,
            cell_h.round_ties_even() as usize,
        ),
        scale_resolution,
        size_divisor,
        allow_upscale,
    );
    (best_w * grid_x, best_h * grid_y)
}

/// Select the `[cols, rows]` slice grid minimizing log aspect-ratio error.
pub fn get_sliced_grid(
    width: usize,
    height: usize,
    scale_resolution: usize,
    max_slice_nums: usize,
) -> Option<[usize; 2]> {
    if width == 0 || height == 0 || max_slice_nums <= 1 {
        return None;
    }
    let log_ratio = (width as f64 / height as f64).ln();
    let ratio = (width as f64 * height as f64) / ((scale_resolution * scale_resolution) as f64);
    let multiple = (ratio.ceil() as usize).min(max_slice_nums);
    if multiple <= 1 {
        return None;
    }
    let mut candidate_nums = Vec::with_capacity(3);
    for cand in [multiple.saturating_sub(1), multiple, multiple + 1] {
        if cand > 1 && cand <= max_slice_nums {
            candidate_nums.push(cand);
        }
    }
    let mut best_grid: Option<[usize; 2]> = None;
    let mut min_error = f64::INFINITY;
    for num in candidate_nums {
        for cols in 1..=num {
            if num.is_multiple_of(cols) {
                let rows = num / cols;
                let err = (log_ratio - (cols as f64 / rows as f64).ln()).abs();
                if err < min_error {
                    min_error = err;
                    best_grid = Some([cols, rows]);
                }
            }
        }
    }
    best_grid
}

fn normalize_rgb_hwc(img: &RgbImage, cfg: &MiniCpmImageConfig) -> MiniCpmSlicePatch {
    let w = img.width() as usize;
    let h = img.height() as usize;
    let mean = cfg.norm_mean;
    let std = cfg.norm_std;
    let mut pixels_hwc = Vec::with_capacity(h * w * 3);
    for px in img.pixels() {
        pixels_hwc.push((px[0] as f32 / 255.0 - mean[0]) / std[0]);
        pixels_hwc.push((px[1] as f32 / 255.0 - mean[1]) / std[1]);
        pixels_hwc.push((px[2] as f32 / 255.0 - mean[2]) / std[2]);
    }
    MiniCpmSlicePatch {
        pixels_hwc,
        pixel_size: [h, w],
        target_size: [h / cfg.patch_size, w / cfg.patch_size],
    }
}

/// Preprocess an RGB image following `MiniCPMVImageProcessor`.
pub fn preprocess_minicpm_image(
    img: &RgbImage,
    cfg: &MiniCpmImageConfig,
    max_slice_nums_override: Option<usize>,
) -> Result<MiniCpmProcessedImage, MediaError> {
    let orig_w = img.width() as usize;
    let orig_h = img.height() as usize;
    if orig_w == 0 || orig_h == 0 {
        return Err(MediaError::Invalid("image has zero dimension".into()));
    }
    let patch_size = cfg.patch_size;
    let size_divisor = cfg.effective_size_divisor();
    let token_divisor = cfg.token_divisor();
    let patch_unit = patch_size * patch_size * token_divisor;

    if !cfg.slice_mode {
        let rw = ensure_divide(orig_w as f64, size_divisor);
        let rh = ensure_divide(orig_h as f64, size_divisor);
        let resized = if (rw, rh) == (orig_w, orig_h) {
            img.clone()
        } else {
            pillow_resample::resize_rgb8(img, rw as u32, rh as u32, ResampleFilter::Bicubic)
        };
        let source_visual_tokens = (rw * rh) / patch_unit;
        return Ok(MiniCpmProcessedImage {
            patches: vec![normalize_rgb_hwc(&resized, cfg)],
            grid: None,
            source_visual_tokens,
            patch_visual_tokens: 0,
        });
    }

    let max_slices = max_slice_nums_override.unwrap_or(cfg.max_slice_nums);
    if max_slices == 0 {
        return Err(MediaError::Invalid(
            "max_slice_nums must be at least 1".into(),
        ));
    }

    let best_grid = get_sliced_grid(orig_w, orig_h, cfg.scale_resolution, max_slices);
    let mut patches = Vec::new();
    let (source_w, source_h) = find_best_resize(
        (orig_w, orig_h),
        cfg.scale_resolution,
        size_divisor,
        best_grid.is_none(),
    );
    let source_img = pillow_resample::resize_rgb8(
        img,
        source_w as u32,
        source_h as u32,
        ResampleFilter::Bicubic,
    );
    let source_visual_tokens = (source_w * source_h) / patch_unit;
    patches.push(normalize_rgb_hwc(&source_img, cfg));

    let mut patch_visual_tokens = 0usize;
    if let Some([cols, rows]) = best_grid {
        let (refine_w, refine_h) = get_refine_size(
            (orig_w, orig_h),
            [cols, rows],
            cfg.scale_resolution,
            size_divisor,
            true,
        );
        let refine_img = pillow_resample::resize_rgb8(
            img,
            refine_w as u32,
            refine_h as u32,
            ResampleFilter::Bicubic,
        );
        let cell_w = refine_w / cols;
        let cell_h = refine_h / rows;
        patch_visual_tokens = (cell_w * cell_h) / patch_unit;
        for r in 0..rows {
            for c in 0..cols {
                let crop = image::imageops::crop_imm(
                    &refine_img,
                    (c * cell_w) as u32,
                    (r * cell_h) as u32,
                    cell_w as u32,
                    cell_h as u32,
                )
                .to_image();
                patches.push(normalize_rgb_hwc(&crop, cfg));
            }
        }
    }

    Ok(MiniCpmProcessedImage {
        patches,
        grid: best_grid,
        source_visual_tokens,
        patch_visual_tokens,
    })
}

/// Load an image file from disk and preprocess it for MiniCPM-o 5.5.
pub fn preprocess_minicpm_file(
    path: &Path,
    cfg: &MiniCpmImageConfig,
    max_slice_nums_override: Option<usize>,
) -> Result<MiniCpmProcessedImage, MediaError> {
    let img = image::open(path)
        .map_err(|e| MediaError::Invalid(format!("{}: {e}", path.display())))?
        .to_rgb8();
    preprocess_minicpm_image(&img, cfg, max_slice_nums_override)
}

/// Replace each `(<image>./</image>)` marker in a rendered prompt with the
/// expanded MiniCPM-o image/slice placeholder sequence in order.
pub fn expand_minicpm_image_placeholders(
    rendered_prompt: &str,
    images: &[MiniCpmProcessedImage],
    cfg: &MiniCpmImageConfig,
) -> Result<String, MediaError> {
    const MARKER: &str = "(<image>./</image>)";
    let mut out = String::with_capacity(rendered_prompt.len() + images.len() * 128);
    let mut rest = rendered_prompt;
    let mut idx = 0usize;
    while let Some(pos) = rest.find(MARKER) {
        if idx >= images.len() {
            return Err(MediaError::Invalid(format!(
                "prompt contains more image markers than the {} provided image(s)",
                images.len()
            )));
        }
        out.push_str(&rest[..pos]);
        out.push_str(&images[idx].placeholder(idx, cfg));
        rest = &rest[pos + MARKER.len()..];
        idx += 1;
    }
    if idx < images.len() {
        return Err(MediaError::Invalid(format!(
            "provided {} image(s) but prompt only contained {idx} {MARKER} marker(s)",
            images.len()
        )));
    }
    out.push_str(rest);
    Ok(out)
}

/// Find the `[start, end)` token spans of every visual block inside
/// `input_ids`: each `<image>...<unk>...</image>` thumbnail and each
/// `<slice>...<unk>...</slice>` detail crop, in sequence order.
pub fn find_image_bounds(
    input_ids: &[u32],
    im_start_id: u32,
    im_end_id: u32,
    slice_start_id: u32,
    slice_end_id: u32,
) -> Vec<(usize, usize)> {
    let mut bounds = Vec::new();
    let mut i = 0usize;
    while i < input_ids.len() {
        let tok = input_ids[i];
        let close = if tok == im_start_id {
            Some(im_end_id)
        } else if tok == slice_start_id {
            Some(slice_end_id)
        } else {
            None
        };
        if let Some(end_tok) = close {
            let content_start = i + 1;
            if let Some(rel_end) = input_ids[content_start..]
                .iter()
                .position(|&t| t == end_tok)
            {
                let content_end = content_start + rel_end;
                if content_end > content_start {
                    bounds.push((content_start, content_end));
                }
                i = content_end + 1;
                continue;
            }
        }
        i += 1;
    }
    bounds
}

/// Compute the exact number of audio placeholder tokens emitted by
/// `MiniCpmOAudioEncoder::encode_waveform` for a mono 16 kHz clip of
/// `num_samples_16k` samples (with 30 s chunking matching `processing_minicpmo.py`).
pub fn minicpm_audio_token_count(
    num_samples_16k: usize,
    hop_length: usize,
    pool_step: usize,
) -> usize {
    if num_samples_16k == 0 || hop_length == 0 || pool_step == 0 {
        return 0;
    }
    const MAX_CHUNK_SAMPLES: usize = 30 * 16_000;
    let mut total = 0usize;
    let mut start = 0usize;
    while start < num_samples_16k {
        let len = (num_samples_16k - start).min(MAX_CHUNK_SAMPLES);
        let mel_frames = len / hop_length;
        if mel_frames > 0 {
            let conv2_frames = (mel_frames - 1) / 2 + 1;
            total += conv2_frames / pool_step;
        }
        start += len;
    }
    total
}

/// Format an audio placeholder string matching `MiniCPMOProcessor.get_audio_placeholder`.
///
/// When `stream_input` is `true`, splits `total_tokens` into `chunk_tokens`-sized
/// `<|audio_start|><unk>...<|audio_end|>` segments (10 tokens = 1 s at 10 Hz).
pub fn format_minicpm_audio_placeholder(
    total_tokens: usize,
    stream_input: bool,
    chunk_tokens: usize,
    audio_start: &str,
    audio_end: &str,
    unk: &str,
) -> String {
    if total_tokens == 0 {
        return String::new();
    }
    if !stream_input || chunk_tokens == 0 {
        return format!("{audio_start}{}{audio_end}", unk.repeat(total_tokens));
    }
    let mut out = String::new();
    let mut remaining = total_tokens;
    while remaining > 0 {
        let n = remaining.min(chunk_tokens);
        out.push_str(audio_start);
        for _ in 0..n {
            out.push_str(unk);
        }
        out.push_str(audio_end);
        remaining -= n;
    }
    out
}

/// Replace each `<audio>./</audio>` marker in a rendered prompt with the expanded
/// MiniCPM-o audio placeholder sequence in order.
pub fn expand_minicpm_audio_placeholders(
    rendered_prompt: &str,
    audio_token_counts: &[usize],
    stream_input: bool,
    chunk_tokens: usize,
) -> Result<String, MediaError> {
    const MARKER: &str = "<audio>./</audio>";
    let mut out = String::with_capacity(rendered_prompt.len() + audio_token_counts.len() * 64);
    let mut rest = rendered_prompt;
    let mut idx = 0usize;
    while let Some(pos) = rest.find(MARKER) {
        if idx >= audio_token_counts.len() {
            return Err(MediaError::Invalid(format!(
                "prompt contains more audio markers than the {} provided audio clip(s)",
                audio_token_counts.len()
            )));
        }
        out.push_str(&rest[..pos]);
        out.push_str(&format_minicpm_audio_placeholder(
            audio_token_counts[idx],
            stream_input,
            chunk_tokens,
            "<|audio_start|>",
            "<|audio_end|>",
            "<unk>",
        ));
        rest = &rest[pos + MARKER.len()..];
        idx += 1;
    }
    if idx < audio_token_counts.len() {
        return Err(MediaError::Invalid(format!(
            "provided {} audio clip(s) but prompt only contained {idx} {MARKER} marker(s)",
            audio_token_counts.len()
        )));
    }
    out.push_str(rest);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg_5_5() -> MiniCpmImageConfig {
        MiniCpmImageConfig::default()
    }

    #[test]
    fn small_square_image_uses_single_thumbnail_divisible_by_56() {
        let cfg = cfg_5_5();
        let img = RgbImage::from_pixel(200, 200, image::Rgb([128, 64, 192]));
        let processed = preprocess_minicpm_image(&img, &cfg, None).expect("preprocess");
        assert!(processed.grid.is_none());
        assert_eq!(processed.patches.len(), 1);
        let p = &processed.patches[0];
        assert_eq!(p.pixel_size, [448, 448]);
        assert_eq!(p.pixel_size[0] % 56, 0);
        assert_eq!(p.pixel_size[1] % 56, 0);
        assert_eq!(p.target_size, [32, 32]);
        assert_eq!(processed.source_visual_tokens, 64);
        assert_eq!(processed.patch_visual_tokens, 0);
        assert_eq!(processed.total_visual_tokens(), 64);
        assert!(
            p.pixels_hwc
                .iter()
                .all(|v| v.is_finite() && *v >= -1.01 && *v <= 1.01)
        );
    }

    #[test]
    fn high_res_landscape_slices_into_expected_grid_and_tokens() {
        let cfg = cfg_5_5();
        // 1344 x 672 -> ratio = (1344*672)/(448*448) = 4.5 -> ceil = 5, 2:1 aspect -> [3, 2] or [2, 1]
        let img = RgbImage::from_pixel(1344, 672, image::Rgb([255, 0, 127]));
        let processed = preprocess_minicpm_image(&img, &cfg, None).expect("preprocess");
        let [cols, rows] = processed.grid.expect("should slice");
        assert_eq!(processed.patches.len(), 1 + cols * rows);
        for patch in &processed.patches {
            assert_eq!(patch.pixel_size[0] % 56, 0);
            assert_eq!(patch.pixel_size[1] % 56, 0);
            assert_eq!(patch.target_size[0] * 14, patch.pixel_size[0]);
            assert_eq!(patch.target_size[1] * 14, patch.pixel_size[1]);
        }
        assert_eq!(processed.source_visual_tokens, 66);
        let placeholder = processed.placeholder(0, &cfg);
        assert!(placeholder.starts_with("<image_id>0</image_id><image>"));
        assert!(placeholder.contains("<slice>"));
        if rows > 1 {
            assert!(placeholder.contains('\n'));
        }
    }

    #[test]
    fn expands_placeholders_and_finds_bounds() {
        let cfg = cfg_5_5();
        let img = RgbImage::from_pixel(1000, 1000, image::Rgb([10, 20, 30]));
        let processed = preprocess_minicpm_image(&img, &cfg, Some(4)).expect("preprocess");
        assert_eq!(processed.grid, Some([2, 2]));
        let expanded = expand_minicpm_image_placeholders(
            "Hi (<image>./</image>)!",
            std::slice::from_ref(&processed),
            &cfg,
        )
        .expect("expand");
        assert!(!expanded.contains("(<image>./</image>)"));
        assert!(expanded.contains("<image_id>0</image_id>"));

        // Simulate tokenization with distinct special IDs.
        let (im_s, im_e, sl_s, sl_e, unk, nl) = (100u32, 101, 102, 103, 1, 10);
        let mut ids = vec![5, im_s];
        ids.extend(std::iter::repeat_n(unk, processed.source_visual_tokens));
        ids.push(im_e);
        for r in 0..2 {
            if r > 0 {
                ids.push(nl);
            }
            for _ in 0..2 {
                ids.push(sl_s);
                ids.extend(std::iter::repeat_n(unk, processed.patch_visual_tokens));
                ids.push(sl_e);
            }
        }
        ids.push(6);
        let bounds = find_image_bounds(&ids, im_s, im_e, sl_s, sl_e);
        assert_eq!(bounds.len(), 5);
        assert_eq!(bounds[0].1 - bounds[0].0, processed.source_visual_tokens);
        for b in &bounds[1..] {
            assert_eq!(b.1 - b.0, processed.patch_visual_tokens);
        }
    }

    #[test]
    fn get_sliced_grid_matches_reference_aspect_logic() {
        assert_eq!(get_sliced_grid(448, 448, 448, 9), None);
        assert_eq!(get_sliced_grid(896, 896, 448, 9), Some([2, 2]));
        assert_eq!(get_sliced_grid(1344, 448, 448, 9), Some([3, 1]));
        assert_eq!(get_sliced_grid(448, 1344, 448, 9), Some([1, 3]));
    }

    #[test]
    fn audio_token_counts_and_stream_placeholder_expansion() {
        assert_eq!(minicpm_audio_token_count(16_000, 160, 5), 10);
        assert_eq!(minicpm_audio_token_count(40_000, 160, 5), 25);
        // 35 s = 30 s (300 tokens) + 5 s (50 tokens) = 350 tokens.
        assert_eq!(minicpm_audio_token_count(35 * 16_000, 160, 5), 350);

        let stream_25 = format_minicpm_audio_placeholder(
            25,
            true,
            10,
            "<|audio_start|>",
            "<|audio_end|>",
            "<unk>",
        );
        let expected_25 = format!(
            "{}{}{}",
            "<|audio_start|><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><|audio_end|>",
            "<|audio_start|><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><|audio_end|>",
            "<|audio_start|><unk><unk><unk><unk><unk><|audio_end|>",
        );
        assert_eq!(stream_25, expected_25);

        let expanded =
            expand_minicpm_audio_placeholders("Say <audio>./</audio> ok", &[10], true, 10)
                .expect("expand");
        assert!(expanded.contains(
            "<|audio_start|><unk><unk><unk><unk><unk><unk><unk><unk><unk><unk><|audio_end|>"
        ));
        assert!(expand_minicpm_audio_placeholders("<audio>./</audio>", &[], true, 10).is_err());
        assert!(expand_minicpm_audio_placeholders("plain", &[10], true, 10).is_err());
    }
}
