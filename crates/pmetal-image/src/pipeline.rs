//! Diffusers-compatible tiled super-resolution pipeline for Kandinsky ImageSR 2.0.

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use image::imageops::FilterType;
use image::{DynamicImage, GenericImageView, ImageDecoder, ImageFormat, ImageReader, RgbImage};
use pmetal_runtime::compat::{Array, Dtype, ops};
use pmetal_runtime::inline_array::{
    clear_cache, get_active_memory, get_peak_memory, reset_peak_memory,
};
use serde::{Deserialize, Serialize};

use crate::error::{ImageError, Result};
use crate::kandinsky_dit::{KandinskyImageSrTransformer, QuantizationMode};
use crate::lora::LoraSpec;
use crate::postprocess::{
    BitDepth, ColorFix, apply_color_fix, assemble_dynamic_image, encode_image_bytes,
    resolve_target_dimensions, save_dynamic_image,
};
use crate::tiling::{
    bicubic_resize_plane_f32, bicubic_resize_rgb_f32, boundary_aware_window, pad_to_min_tile_rgb,
    tile_positions,
};
use crate::vae::AutoencoderKl;
use crate::weights::{find_gguf_file, resolve_bundle_dir_and_gguf, resolve_safetensors_files};

/// Legacy creativity timesteps for the earliest x1 release (`default = 0.025`).
pub const LEGACY_X1_CREATIVITY_TIMESTEPS: [f32; 9] =
    [0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.10];

/// Calibrated creativity timesteps (`0..=8`) for `x1`, `x2`, and `x4`.
pub const CREATIVITY_TIMESTEPS_X1: [f32; 9] =
    [0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118];
/// Calibrated creativity timesteps (`0..=8`) for `x2`.
pub const CREATIVITY_TIMESTEPS_X2: [f32; 9] =
    [0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30];
/// Calibrated creativity timesteps (`0..=8`) for `x4`.
pub const CREATIVITY_TIMESTEPS_X4: [f32; 9] = [
    0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38,
];

fn default_upscale_factors() -> Vec<u32> {
    vec![1, 2, 4]
}

fn default_one_step_t_by_factor() -> HashMap<String, f32> {
    HashMap::from([
        ("1".to_string(), CREATIVITY_TIMESTEPS_X1[4]),
        ("2".to_string(), CREATIVITY_TIMESTEPS_X2[4]),
        ("4".to_string(), CREATIVITY_TIMESTEPS_X4[4]),
    ])
}

fn default_tile_size() -> usize {
    1024
}

fn default_overlap() -> f32 {
    0.25
}

fn default_scale_factor() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

/// Top-level `model_index.json` configuration for [`KandinskyImageSrPipeline`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineConfig {
    /// Supported integer upscale factors (`[1, 2, 4]`).
    #[serde(default = "default_upscale_factors")]
    pub upscale_factors: Vec<u32>,
    /// Default flow timestep per upscale factor key (`"1"`, `"2"`, `"4"`).
    #[serde(default = "default_one_step_t_by_factor")]
    pub one_step_t_by_factor: HashMap<String, f32>,
    /// Output tile size in pixels (`1024`).
    #[serde(default = "default_tile_size")]
    pub tile_size: usize,
    /// Fractional low-resolution overlap between adjacent tiles (`0.25`).
    #[serde(default = "default_overlap")]
    pub overlap: f32,
    /// RoPE spatial/temporal scale factor (`[1.0, 1.0, 1.0]`).
    #[serde(default = "default_scale_factor")]
    pub scale_factor: [f32; 3],
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            upscale_factors: default_upscale_factors(),
            one_step_t_by_factor: default_one_step_t_by_factor(),
            tile_size: default_tile_size(),
            overlap: default_overlap(),
            scale_factor: default_scale_factor(),
        }
    }
}

/// Options controlling a super-resolution run.
#[derive(Debug, Clone)]
pub struct UpscaleOptions {
    /// Output scale factor (`1`, `2`, or `4`).
    pub upscale_factor: u32,
    /// Optional calibrated creativity preset (`0..=8`). Mutually exclusive with `one_step_t`.
    pub creativity: Option<u8>,
    /// Optional explicit flow timestep in `(0, 1)`. Mutually exclusive with `creativity`.
    pub one_step_t: Option<f32>,
    /// Optional tile size override (defaults to bundle `tile_size`, typically `1024`).
    pub tile_size: Option<usize>,
    /// Optional tile overlap override in `[0, 1)`. Defaults to bundle `overlap` (`0.25`).
    pub overlap: Option<f32>,
    /// Color-shift correction algorithm applied after tile blending.
    pub color_fix: ColorFix,
    /// Output pixel depth (`Bits8` or `Bits16`).
    pub bit_depth: BitDepth,
    /// JPEG encoder quality (`1..=100`, default `92`).
    pub quality: u8,
    /// Optional exact target output width (triggers Lanczos3 resample after upscale).
    pub target_width: Option<u32>,
    /// Optional exact target output height (triggers Lanczos3 resample after upscale).
    pub target_height: Option<u32>,
    /// Stage execution: encode all tiles -> DiT all latents -> decode all latents.
    pub staged: bool,
    /// Enable tiled VAE encoding/decoding inside each pixel tile to cut peak VRAM.
    pub vae_tiling: bool,
    /// Pixel tile size for VAE tiling when `vae_tiling` is true (defaults to `512`).
    pub vae_tile_size: Option<usize>,
    /// Number of recursive passes (`1` = single pass; `2` applies `×scale` twice for `scale²` total magnification).
    pub recursive_passes: usize,
    /// Collect explicit synchronized per-stage timings (`StageProfile`).
    pub profile: bool,
}

impl Default for UpscaleOptions {
    fn default() -> Self {
        Self {
            upscale_factor: 4,
            creativity: None,
            one_step_t: None,
            tile_size: None,
            overlap: None,
            color_fix: ColorFix::None,
            bit_depth: BitDepth::Bits8,
            quality: 92,
            target_width: None,
            target_height: None,
            staged: false,
            vae_tiling: false,
            vae_tile_size: None,
            recursive_passes: 1,
            profile: false,
        }
    }
}

/// Per-tile progress notification passed to caller callbacks.
#[derive(Debug, Clone, Copy)]
pub struct TileProgress {
    /// 1-based index of the current recursive pass.
    pub pass_index: usize,
    /// Total number of recursive passes configured.
    pub total_passes: usize,
    /// 1-based index of the completed tile within the current pass.
    pub tile_index: usize,
    /// Total number of tiles in the grid.
    pub total_tiles: usize,
    /// Tile evaluation time in seconds.
    pub elapsed_secs: f64,
}

/// Detailed wall-clock breakdown collected when [`UpscaleOptions::profile`] is `true`.
#[derive(Debug, Clone, Copy, Default)]
pub struct StageProfile {
    /// Model load time in seconds.
    pub load_secs: f64,
    /// VAE encoder wall-clock time across all tiles.
    pub vae_encode_secs: f64,
    /// 3D DiT transformer wall-clock time across all tiles.
    pub dit_secs: f64,
    /// VAE decoder wall-clock time across all tiles.
    pub vae_decode_secs: f64,
    /// Host CPU resize/blend/postprocess wall-clock time.
    pub cpu_secs: f64,
    /// Peak MLX GPU memory observed during the run, in bytes.
    pub peak_memory_bytes: usize,
}

/// Summary statistics returned by [`KandinskyImageSrPipeline::upscale_image`] and
/// [`KandinskyImageSrPipeline::upscale_file`].
#[derive(Debug, Clone)]
pub struct UpscaleReport {
    /// Input width and height in pixels.
    pub input_size: (u32, u32),
    /// Output width and height in pixels.
    pub output_size: (u32, u32),
    /// Applied scale factor.
    pub upscale_factor: u32,
    /// Resolved one-step flow timestep `t`.
    pub timestep: f32,
    /// Total number of tiles evaluated across all passes.
    pub tiles: usize,
    /// Number of recursive passes executed (`>= 1`).
    pub passes: usize,
    /// Total inference wall-clock duration in seconds (excluding disk write).
    pub elapsed_secs: f64,
    /// Active MLX GPU memory reported after the run, in bytes.
    pub active_memory_bytes: usize,
    /// Per-stage profiling breakdown when requested via [`UpscaleOptions::profile`].
    pub profile: Option<StageProfile>,
}

/// Choose the smallest supported upscale factor covering an explicit `(target_width, target_height)`.
pub fn choose_factor_for_target(
    supported: &[u32],
    orig_w: u32,
    orig_h: u32,
    target_w: Option<u32>,
    target_h: Option<u32>,
) -> u32 {
    let rw = target_w
        .map(|w| w as f64 / orig_w.max(1) as f64)
        .unwrap_or(1.0);
    let rh = target_h
        .map(|h| h as f64 / orig_h.max(1) as f64)
        .unwrap_or(1.0);
    let needed = rw.max(rh);
    let mut sorted = supported.to_vec();
    sorted.sort_unstable();
    for &f in &sorted {
        if f64::from(f) >= needed - 1e-6 {
            return f;
        }
    }
    *sorted.last().unwrap_or(&4)
}

/// Kandinsky ImageSR 2.0 tiled inference pipeline backed by MLX.
#[derive(Debug)]
pub struct KandinskyImageSrPipeline {
    config: PipelineConfig,
    transformer: KandinskyImageSrTransformer,
    vae: AutoencoderKl,
    load_secs: f64,
}

impl KandinskyImageSrPipeline {
    /// Load a Kandinsky ImageSR Diffusers bundle directory containing `model_index.json`,
    /// `transformer/`, and `vae/`.
    pub fn from_dir(model_dir: &Path, quantize: QuantizationMode) -> Result<Self> {
        Self::from_dir_with_options(model_dir, quantize, None, &[])
    }

    /// Load a Kandinsky ImageSR bundle with optional GGUF transformer override and LoRA adapters.
    pub fn from_dir_with_options(
        model_dir: &Path,
        quantize: QuantizationMode,
        transformer_gguf: Option<&Path>,
        loras: &[LoraSpec],
    ) -> Result<Self> {
        let start = Instant::now();
        let (resolved_dir, inferred_gguf) =
            resolve_bundle_dir_and_gguf(model_dir, transformer_gguf).unwrap_or_else(|| {
                (
                    model_dir.to_path_buf(),
                    transformer_gguf.map(Path::to_path_buf),
                )
            });
        let index_path = resolved_dir.join("model_index.json");
        let config: PipelineConfig = if index_path.is_file() {
            serde_json::from_str(&std::fs::read_to_string(&index_path)?)?
        } else {
            return Err(ImageError::InvalidConfig(format!(
                "missing model_index.json in {}",
                resolved_dir.display()
            )));
        };

        let transformer_dir = resolved_dir.join("transformer");
        let vae_dir = resolved_dir.join("vae");
        if !transformer_dir.is_dir() {
            return Err(ImageError::InvalidConfig(format!(
                "missing transformer directory in {}",
                resolved_dir.display()
            )));
        }
        if !vae_dir.is_dir() {
            return Err(ImageError::InvalidConfig(format!(
                "missing vae directory in {}",
                resolved_dir.display()
            )));
        }

        // Auto-detect bundle-root GGUF files (e.g. Kandinsky-ImageSR-2.0-GGUF stores
        // `Kandinsky-ImageSR-2.0-x1-Q8_0.gguf` at the bundle root next to `transformer/config.json`).
        let effective_gguf = match inferred_gguf {
            Some(p) => Some(p),
            None if resolve_safetensors_files(&transformer_dir).is_err()
                && find_gguf_file(&transformer_dir)?.is_none() =>
            {
                find_gguf_file(&resolved_dir)?
            }
            None => None,
        };

        let transformer = KandinskyImageSrTransformer::from_dir_with_options(
            &transformer_dir,
            Dtype::Bfloat16,
            quantize,
            effective_gguf.as_deref(),
            loras,
        )?;
        let vae = AutoencoderKl::from_dir(&vae_dir, Dtype::Bfloat16)?;

        Ok(Self {
            config,
            transformer,
            vae,
            load_secs: start.elapsed().as_secs_f64(),
        })
    }

    /// Construct a pipeline from pre-built components (useful in unit tests).
    pub fn from_parts(
        config: PipelineConfig,
        transformer: KandinskyImageSrTransformer,
        vae: AutoencoderKl,
    ) -> Self {
        Self {
            config,
            transformer,
            vae,
            load_secs: 0.0,
        }
    }

    /// Return pipeline configuration.
    pub fn config(&self) -> &PipelineConfig {
        &self.config
    }

    /// Return the underlying transformer reference.
    pub fn transformer(&self) -> &KandinskyImageSrTransformer {
        &self.transformer
    }

    /// Return the underlying VAE reference.
    pub fn vae(&self) -> &AutoencoderKl {
        &self.vae
    }

    /// Persist the pipeline (including quantized / LoRA-merged transformer weights) to `output_dir`
    /// as a directly loadable Diffusers/PMetal bundle.
    pub fn save_quantized(&self, output_dir: &Path) -> Result<()> {
        std::fs::create_dir_all(output_dir)?;
        std::fs::write(
            output_dir.join("model_index.json"),
            serde_json::to_string_pretty(&self.config)?,
        )?;
        self.transformer
            .save_to_dir(&output_dir.join("transformer"))?;
        self.vae.save_to_dir(&output_dir.join("vae"))?;
        Ok(())
    }

    /// Resolve the flow timestep from `upscale_factor`, optional `one_step_t`, and optional
    /// calibrated `creativity` (`0..=8`), validating against the loaded transformer.
    pub fn resolve_timestep(
        &self,
        upscale_factor: u32,
        one_step_t: Option<f32>,
        creativity: Option<u8>,
    ) -> Result<f32> {
        if one_step_t.is_some() && creativity.is_some() {
            return Err(ImageError::InvalidInput(
                "one_step_t and creativity are mutually exclusive".to_string(),
            ));
        }

        let timestep = if let Some(level) = creativity {
            if level > 8 {
                return Err(ImageError::InvalidInput(format!(
                    "creativity must be in 0..=8, got {level}"
                )));
            }
            let table = match upscale_factor {
                1 => {
                    if self.config.one_step_t_by_factor.get("1").copied()
                        == Some(LEGACY_X1_CREATIVITY_TIMESTEPS[4])
                    {
                        &LEGACY_X1_CREATIVITY_TIMESTEPS
                    } else {
                        &CREATIVITY_TIMESTEPS_X1
                    }
                }
                2 => &CREATIVITY_TIMESTEPS_X2,
                4 => &CREATIVITY_TIMESTEPS_X4,
                _ => {
                    return Err(ImageError::InvalidInput(
                        "creativity presets are available only for upscale factors 1, 2, and 4"
                            .to_string(),
                    ));
                }
            };
            table[level as usize]
        } else if let Some(raw) = one_step_t {
            raw
        } else {
            self.config
                .one_step_t_by_factor
                .get(&upscale_factor.to_string())
                .copied()
                .ok_or_else(|| {
                    ImageError::InvalidInput(format!(
                        "no default timestep configured for x{upscale_factor}"
                    ))
                })?
        };

        self.transformer.validate_timestep(timestep)?;
        Ok(timestep)
    }

    fn vae_encode_scaled(
        &self,
        tile_rgb_f32: &[f32],
        tile_size: usize,
        vae_tile: Option<usize>,
    ) -> Result<Array> {
        let pixels =
            Array::from_f32_slice(tile_rgb_f32, &[1, tile_size as i32, tile_size as i32, 3]);
        let vae_in = pixels
            .multiply(&Array::from_f32(2.0))
            .subtract(&Array::from_f32(1.0));
        let encoded = match vae_tile {
            Some(vt) => self.vae.encode_mode_tiled(&vae_in, vt, vt / 4)?,
            None => self.vae.encode_mode(&vae_in)?,
        };
        let scaling = self.vae.config().scaling_factor;
        Ok(encoded
            .as_dtype(Dtype::Float32.as_i32())
            .multiply(&Array::from_f32(scaling)))
    }

    fn dit_step(&self, lq: &Array, timestep: f32) -> Result<Array> {
        let latent = lq.expand_dims(1);
        let hidden = if self.transformer.config().visual_cond {
            let ls = latent.shape();
            let mask = Array::ones_f32(&[ls[0], ls[1], ls[2], ls[3], 1]);
            ops::concatenate_owned_axis(&[latent.clone(), latent, mask], -1)
        } else {
            latent
        };
        let pred = self
            .transformer
            .forward(&hidden, timestep, self.config.scale_factor)?
            .squeeze(1)
            .as_dtype(Dtype::Float32.as_i32());
        Ok(lq.subtract(&pred.multiply(&Array::from_f32(timestep))))
    }

    fn vae_decode_rgb01(
        &self,
        corrected_scaled: &Array,
        vae_tile_lat: Option<usize>,
    ) -> Result<Array> {
        let scaling = self.vae.config().scaling_factor;
        let unscaled = corrected_scaled.divide(&Array::from_f32(scaling));
        let decoded = match vae_tile_lat {
            Some(vt) => self.vae.decode_tiled(&unscaled, vt, vt / 4)?,
            None => self.vae.decode(&unscaled)?,
        }
        .as_dtype(Dtype::Float32.as_i32());

        let zero = Array::from_f32(0.0);
        let one = Array::from_f32(1.0);
        let neg_one = Array::from_f32(-1.0);
        let half = Array::from_f32(0.5);
        let out = ops::clip(&decoded, Some(&neg_one), Some(&one))
            .add(&one)
            .multiply(&half);
        Ok(ops::clip(&out, Some(&zero), Some(&one)))
    }

    fn build_tile_graph(
        &self,
        tile_rgb_f32: &[f32],
        tile_size: usize,
        timestep: f32,
        vae_tile_px: Option<usize>,
        vae_tile_lat: Option<usize>,
    ) -> Result<Array> {
        let lq = self.vae_encode_scaled(tile_rgb_f32, tile_size, vae_tile_px)?;
        let corrected = self.dit_step(&lq, timestep)?;
        self.vae_decode_rgb01(&corrected, vae_tile_lat)
    }

    fn eval_tile_profiled(
        &self,
        tile_rgb_f32: &[f32],
        tile_size: usize,
        timestep: f32,
        vae_tile_px: Option<usize>,
        vae_tile_lat: Option<usize>,
        prof: &mut StageProfile,
    ) -> Result<Vec<f32>> {
        let t0 = Instant::now();
        let lq = self.vae_encode_scaled(tile_rgb_f32, tile_size, vae_tile_px)?;
        lq.eval();
        prof.vae_encode_secs += t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        let corrected = self.dit_step(&lq, timestep)?;
        corrected.eval();
        prof.dit_secs += t1.elapsed().as_secs_f64();

        let t2 = Instant::now();
        let out = self.vae_decode_rgb01(&corrected, vae_tile_lat)?;
        out.eval();
        prof.vae_decode_secs += t2.elapsed().as_secs_f64();

        Ok(out.as_slice::<f32>().to_vec())
    }

    /// Super-resolve an in-memory image returning an 8-bit RGB image and report.
    pub fn upscale_image(
        &self,
        img: &DynamicImage,
        options: &UpscaleOptions,
        progress: Option<&mut dyn FnMut(TileProgress)>,
    ) -> Result<(RgbImage, UpscaleReport)> {
        let (dyn_img, report) = self.upscale_dynamic_image(img, options, progress)?;
        Ok((dyn_img.to_rgb8(), report))
    }

    /// Super-resolve an in-memory image, preserving RGBA alpha, 16-bit depth, color-fix,
    /// recursive multi-pass execution, and target dimension resizing according to `options`.
    pub fn upscale_dynamic_image(
        &self,
        img: &DynamicImage,
        options: &UpscaleOptions,
        mut progress: Option<&mut dyn FnMut(TileProgress)>,
    ) -> Result<(DynamicImage, UpscaleReport)> {
        if options.recursive_passes == 0 {
            return Err(ImageError::InvalidInput(
                "recursive_passes must be at least 1".to_string(),
            ));
        }
        let passes = options.recursive_passes;
        if passes == 1 {
            return self.upscale_dynamic_image_once(img, options, 1, 1, progress);
        }

        let total_start = Instant::now();
        let orig_dims = img.dimensions();
        let mut cur_img = img.clone();
        let mut total_tiles = 0usize;
        let mut last_timestep = 0.0f32;
        let mut agg_prof = StageProfile {
            load_secs: self.load_secs,
            ..StageProfile::default()
        };

        for pass in 0..passes {
            let is_last = pass + 1 == passes;
            let mut pass_opts = options.clone();
            pass_opts.recursive_passes = 1;
            if !is_last {
                // Keep intermediate passes unresized in 16-bit precision so banding does not
                // compound across recursive iterations.
                pass_opts.target_width = None;
                pass_opts.target_height = None;
                pass_opts.bit_depth = BitDepth::Bits16;
            }
            let (out_img, rep) = self.upscale_dynamic_image_once(
                &cur_img,
                &pass_opts,
                pass + 1,
                passes,
                progress.as_deref_mut(),
            )?;
            total_tiles += rep.tiles;
            last_timestep = rep.timestep;
            if let Some(p) = rep.profile {
                agg_prof.vae_encode_secs += p.vae_encode_secs;
                agg_prof.dit_secs += p.dit_secs;
                agg_prof.vae_decode_secs += p.vae_decode_secs;
                agg_prof.cpu_secs += p.cpu_secs;
                agg_prof.peak_memory_bytes = agg_prof.peak_memory_bytes.max(p.peak_memory_bytes);
            }
            cur_img = out_img;
        }

        let report = UpscaleReport {
            input_size: orig_dims,
            output_size: cur_img.dimensions(),
            upscale_factor: options.upscale_factor,
            timestep: last_timestep,
            tiles: total_tiles,
            passes,
            elapsed_secs: total_start.elapsed().as_secs_f64(),
            active_memory_bytes: get_active_memory(),
            profile: options.profile.then_some(agg_prof),
        };
        Ok((cur_img, report))
    }

    fn upscale_dynamic_image_once(
        &self,
        img: &DynamicImage,
        options: &UpscaleOptions,
        pass_index: usize,
        total_passes: usize,
        mut progress: Option<&mut (dyn FnMut(TileProgress) + '_)>,
    ) -> Result<(DynamicImage, UpscaleReport)> {
        let factor = options.upscale_factor;
        if factor == 0 || !self.config.upscale_factors.contains(&factor) {
            return Err(ImageError::InvalidInput(format!(
                "this model bundle supports upscale_factor {:?}, got {factor}",
                self.config.upscale_factors
            )));
        }

        let tile_size = options.tile_size.unwrap_or(self.config.tile_size);
        let overlap = options.overlap.unwrap_or(self.config.overlap);
        if tile_size == 0 || tile_size % factor as usize != 0 {
            return Err(ImageError::InvalidInput(format!(
                "tile_size ({tile_size}) must be positive and divisible by upscale_factor ({factor})"
            )));
        }
        let vae_scale = self.vae.config().spatial_scale_factor();
        if let Some(baked_lat) = self.transformer.config().baked_latent_size {
            let expected_tile = baked_lat * vae_scale;
            if tile_size != expected_tile {
                return Err(ImageError::InvalidInput(format!(
                    "this baked transformer requires tile_size={expected_tile}, got {tile_size}"
                )));
            }
        }
        if !(0.0..1.0).contains(&overlap) {
            return Err(ImageError::InvalidInput(format!(
                "overlap must lie in [0, 1), got {overlap}"
            )));
        }

        let timestep = self.resolve_timestep(factor, options.one_step_t, options.creativity)?;

        let has_alpha = img.color().has_alpha();
        let (orig_w, orig_h) = img.dimensions();
        let orig_w_u = orig_w as usize;
        let orig_h_u = orig_h as usize;
        if orig_w_u == 0 || orig_h_u == 0 {
            return Err(ImageError::InvalidInput(
                "input image must have non-zero width and height".to_string(),
            ));
        }

        let run_start = Instant::now();
        reset_peak_memory();
        let mut prof = StageProfile {
            load_secs: self.load_secs,
            ..StageProfile::default()
        };

        let cpu_t0 = Instant::now();
        let (src_f32, src_alpha): (Vec<f32>, Option<Vec<f32>>) = match img {
            DynamicImage::ImageRgba16(rgba16) => {
                let raw = rgba16.as_raw();
                let npix = orig_w_u * orig_h_u;
                let mut rgb = Vec::with_capacity(npix * 3);
                let mut alpha = Vec::with_capacity(npix);
                for px in raw.as_chunks::<4>().0 {
                    rgb.push(f32::from(px[0]) / 65535.0);
                    rgb.push(f32::from(px[1]) / 65535.0);
                    rgb.push(f32::from(px[2]) / 65535.0);
                    alpha.push(f32::from(px[3]) / 65535.0);
                }
                (rgb, Some(alpha))
            }
            DynamicImage::ImageRgb16(rgb16) => {
                let rgb = rgb16
                    .as_raw()
                    .iter()
                    .map(|&v| f32::from(v) / 65535.0)
                    .collect();
                (rgb, None)
            }
            _ if has_alpha => {
                let rgba = img.to_rgba8();
                let raw = rgba.as_raw();
                let npix = orig_w_u * orig_h_u;
                let mut rgb = Vec::with_capacity(npix * 3);
                let mut alpha = Vec::with_capacity(npix);
                for px in raw.as_chunks::<4>().0 {
                    rgb.push(f32::from(px[0]) / 255.0);
                    rgb.push(f32::from(px[1]) / 255.0);
                    rgb.push(f32::from(px[2]) / 255.0);
                    alpha.push(f32::from(px[3]) / 255.0);
                }
                (rgb, Some(alpha))
            }
            _ => {
                let rgb8 = img.to_rgb8();
                let rgb = rgb8
                    .as_raw()
                    .iter()
                    .map(|&b| f32::from(b) / 255.0)
                    .collect();
                (rgb, None)
            }
        };

        let lq_tile = tile_size / factor as usize;
        let stride = ((lq_tile as f32) * (1.0 - overlap)).floor().max(1.0) as usize;
        let (padded, pad_h, pad_w) = pad_to_min_tile_rgb(&src_f32, orig_h_u, orig_w_u, lq_tile);
        let tops = tile_positions(pad_h, lq_tile, stride);
        let lefts = tile_positions(pad_w, lq_tile, stride);
        let total_tiles = tops.len() * lefts.len();
        let coords: Vec<(usize, usize, usize, usize)> = tops
            .iter()
            .enumerate()
            .flat_map(|(ri, &top)| {
                lefts
                    .iter()
                    .enumerate()
                    .map(move |(ci, &left)| (ri, ci, top, left))
            })
            .collect();

        let vae_tile_px = if options.vae_tiling {
            Some(options.vae_tile_size.unwrap_or(512).max(vae_scale * 2))
        } else {
            None
        };
        let vae_tile_lat = vae_tile_px.map(|px| (px / vae_scale).max(2));

        let out_pad_w = pad_w * factor as usize;
        let final_w = orig_w_u * factor as usize;
        let final_h = orig_h_u * factor as usize;

        let mut band_accum = vec![0.0f32; tile_size * out_pad_w * 3];
        let mut band_weights = vec![0.0f32; tile_size * out_pad_w];
        let mut band_top_hr = 0usize;
        let mut final_rgb_f32 = vec![0.0f32; final_h * final_w * 3];
        let mut window_cache: HashMap<(bool, bool, bool, bool), Vec<f32>> = HashMap::new();

        let prepare_tile = |top: usize, left: usize| -> Vec<f32> {
            let mut lq_crop = Vec::with_capacity(lq_tile * lq_tile * 3);
            for r in top..(top + lq_tile) {
                let row_start = (r * pad_w + left) * 3;
                lq_crop.extend_from_slice(&padded[row_start..row_start + lq_tile * 3]);
            }
            if factor == 1 {
                lq_crop
            } else {
                bicubic_resize_rgb_f32(&lq_crop, lq_tile, lq_tile, tile_size, tile_size)
            }
        };

        let flush_band_rows = |next_top_hr: usize,
                               band_top_hr: &mut usize,
                               band_accum: &mut [f32],
                               band_weights: &mut [f32],
                               final_rgb_f32: &mut [f32]| {
            if next_top_hr <= *band_top_hr {
                return;
            }
            let advance = next_top_hr - *band_top_hr;
            let flush_rows = advance.min(tile_size);
            for local_r in 0..flush_rows {
                let global_r = *band_top_hr + local_r;
                if global_r >= final_h {
                    break;
                }
                let src_w_off = local_r * out_pad_w;
                let dst_off = global_r * final_w * 3;
                for c in 0..final_w {
                    let inv_w = 1.0 / band_weights[src_w_off + c].max(1e-6);
                    let si = (src_w_off + c) * 3;
                    let di = dst_off + c * 3;
                    final_rgb_f32[di] = (band_accum[si] * inv_w).clamp(0.0, 1.0);
                    final_rgb_f32[di + 1] = (band_accum[si + 1] * inv_w).clamp(0.0, 1.0);
                    final_rgb_f32[di + 2] = (band_accum[si + 2] * inv_w).clamp(0.0, 1.0);
                }
            }
            if advance < tile_size {
                let keep_rows = tile_size - advance;
                band_weights.copy_within(advance * out_pad_w..tile_size * out_pad_w, 0);
                band_weights[keep_rows * out_pad_w..].fill(0.0);
                band_accum.copy_within(advance * out_pad_w * 3..tile_size * out_pad_w * 3, 0);
                band_accum[keep_rows * out_pad_w * 3..].fill(0.0);
            } else {
                band_weights.fill(0.0);
                band_accum.fill(0.0);
            }
            *band_top_hr = next_top_hr;
        };

        let blend_tile =
            |ri: usize,
             ci: usize,
             top_hr: usize,
             left_hr: usize,
             predicted: &[f32],
             band_top_hr: &mut usize,
             band_accum: &mut [f32],
             band_weights: &mut [f32],
             final_rgb_f32: &mut [f32],
             windows: &mut HashMap<(bool, bool, bool, bool), Vec<f32>>| {
                flush_band_rows(top_hr, band_top_hr, band_accum, band_weights, final_rgb_f32);
                let bkey = (
                    ri == 0,
                    ri + 1 == tops.len(),
                    ci == 0,
                    ci + 1 == lefts.len(),
                );
                let window = windows.entry(bkey).or_insert_with(|| {
                    boundary_aware_window(tile_size, tile_size, bkey.0, bkey.1, bkey.2, bkey.3)
                });
                for r in 0..tile_size {
                    let local_r = top_hr + r - *band_top_hr;
                    let w_row = &window[r * tile_size..(r + 1) * tile_size];
                    let p_row = &predicted[r * tile_size * 3..(r + 1) * tile_size * 3];
                    let a_row = &mut band_accum[(local_r * out_pad_w + left_hr) * 3
                        ..(local_r * out_pad_w + left_hr + tile_size) * 3];
                    let wt_row = &mut band_weights
                        [local_r * out_pad_w + left_hr..local_r * out_pad_w + left_hr + tile_size];
                    for c in 0..tile_size {
                        let w = w_row[c];
                        wt_row[c] += w;
                        let o = c * 3;
                        a_row[o] += p_row[o] * w;
                        a_row[o + 1] += p_row[o + 1] * w;
                        a_row[o + 2] += p_row[o + 2] * w;
                    }
                }
            };

        prof.cpu_secs += cpu_t0.elapsed().as_secs_f64();

        if options.staged && !coords.is_empty() {
            // Staged mode: encode all tiles -> DiT all latents -> decode all latents.
            let mut latents = Vec::with_capacity(coords.len());
            for &(_, _, top, left) in &coords {
                let tc = Instant::now();
                let hr_in = prepare_tile(top, left);
                prof.cpu_secs += tc.elapsed().as_secs_f64();
                let tg = Instant::now();
                let lat = self.vae_encode_scaled(&hr_in, tile_size, vae_tile_px)?;
                lat.eval();
                prof.vae_encode_secs += tg.elapsed().as_secs_f64();
                latents.push(lat);
            }
            clear_cache();

            let mut corrected_latents = Vec::with_capacity(latents.len());
            for lat in &latents {
                let tg = Instant::now();
                let corr = self.dit_step(lat, timestep)?;
                corr.eval();
                prof.dit_secs += tg.elapsed().as_secs_f64();
                corrected_latents.push(corr);
            }
            drop(latents);
            clear_cache();

            for (idx, (&(ri, ci, top, left), corr)) in
                coords.iter().zip(corrected_latents.iter()).enumerate()
            {
                let tile_start = Instant::now();
                let tg = Instant::now();
                let decoded = self.vae_decode_rgb01(corr, vae_tile_lat)?;
                decoded.eval();
                prof.vae_decode_secs += tg.elapsed().as_secs_f64();

                let tc = Instant::now();
                let host = decoded.as_slice::<f32>();
                blend_tile(
                    ri,
                    ci,
                    top * factor as usize,
                    left * factor as usize,
                    host,
                    &mut band_top_hr,
                    &mut band_accum,
                    &mut band_weights,
                    &mut final_rgb_f32,
                    &mut window_cache,
                );
                prof.cpu_secs += tc.elapsed().as_secs_f64();

                if let Some(cb) = progress.as_mut() {
                    cb(TileProgress {
                        pass_index,
                        total_passes,
                        tile_index: idx + 1,
                        total_tiles,
                        elapsed_secs: tile_start.elapsed().as_secs_f64(),
                    });
                }
            }
        } else if options.profile {
            for (idx, &(ri, ci, top, left)) in coords.iter().enumerate() {
                let tile_start = Instant::now();
                let tc = Instant::now();
                let hr_in = prepare_tile(top, left);
                prof.cpu_secs += tc.elapsed().as_secs_f64();

                let predicted = self.eval_tile_profiled(
                    &hr_in,
                    tile_size,
                    timestep,
                    vae_tile_px,
                    vae_tile_lat,
                    &mut prof,
                )?;

                let tc2 = Instant::now();
                blend_tile(
                    ri,
                    ci,
                    top * factor as usize,
                    left * factor as usize,
                    &predicted,
                    &mut band_top_hr,
                    &mut band_accum,
                    &mut band_weights,
                    &mut final_rgb_f32,
                    &mut window_cache,
                );
                prof.cpu_secs += tc2.elapsed().as_secs_f64();

                if let Some(cb) = progress.as_mut() {
                    cb(TileProgress {
                        pass_index,
                        total_passes,
                        tile_index: idx + 1,
                        total_tiles,
                        elapsed_secs: tile_start.elapsed().as_secs_f64(),
                    });
                }
            }
        } else if !coords.is_empty() {
            // CPU/GPU double-buffered pipeline with async_eval.
            let tc = Instant::now();
            let first_input = prepare_tile(coords[0].2, coords[0].3);
            prof.cpu_secs += tc.elapsed().as_secs_f64();

            let mut cur_start = Instant::now();
            let mut cur_out = self.build_tile_graph(
                &first_input,
                tile_size,
                timestep,
                vae_tile_px,
                vae_tile_lat,
            )?;
            cur_out.async_eval();

            for i in 0..coords.len() {
                // Prepare next tile on CPU while GPU executes tile i.
                let next_input = if i + 1 < coords.len() {
                    let tc = Instant::now();
                    let inp = prepare_tile(coords[i + 1].2, coords[i + 1].3);
                    prof.cpu_secs += tc.elapsed().as_secs_f64();
                    Some(inp)
                } else {
                    None
                };

                // Synchronize tile i, immediately enqueue tile i+1, then blend tile i on CPU.
                cur_out.eval();
                let elapsed = cur_start.elapsed().as_secs_f64();
                let predicted = cur_out.as_slice::<f32>().to_vec();

                let next_pending = if let Some(ref inp) = next_input {
                    let next_start = Instant::now();
                    let out =
                        self.build_tile_graph(inp, tile_size, timestep, vae_tile_px, vae_tile_lat)?;
                    out.async_eval();
                    Some((next_start, out))
                } else {
                    None
                };

                let tc = Instant::now();
                let (ri, ci, top, left) = coords[i];
                blend_tile(
                    ri,
                    ci,
                    top * factor as usize,
                    left * factor as usize,
                    &predicted,
                    &mut band_top_hr,
                    &mut band_accum,
                    &mut band_weights,
                    &mut final_rgb_f32,
                    &mut window_cache,
                );
                prof.cpu_secs += tc.elapsed().as_secs_f64();

                if let Some(cb) = progress.as_mut() {
                    cb(TileProgress {
                        pass_index,
                        total_passes,
                        tile_index: i + 1,
                        total_tiles,
                        elapsed_secs: elapsed,
                    });
                }

                if let Some((ns, no)) = next_pending {
                    cur_start = ns;
                    cur_out = no;
                }
            }
        }

        // Flush remaining rows of the rolling band accumulator.
        let tc = Instant::now();
        flush_band_rows(
            final_h,
            &mut band_top_hr,
            &mut band_accum,
            &mut band_weights,
            &mut final_rgb_f32,
        );

        if options.color_fix != ColorFix::None {
            let ref_rgb = if factor == 1 {
                src_f32
            } else {
                bicubic_resize_rgb_f32(&src_f32, orig_h_u, orig_w_u, final_h, final_w)
            };
            apply_color_fix(
                &mut final_rgb_f32,
                &ref_rgb,
                final_w,
                final_h,
                options.color_fix,
            );
        }

        let up_alpha = src_alpha.map(|alpha| {
            if factor == 1 {
                alpha
            } else {
                bicubic_resize_plane_f32(&alpha, orig_h_u, orig_w_u, final_h, final_w)
            }
        });

        let mut dyn_out = assemble_dynamic_image(
            &final_rgb_f32,
            up_alpha.as_deref(),
            final_w as u32,
            final_h as u32,
            options.bit_depth,
        )?;

        let (target_w, target_h) = resolve_target_dimensions(
            final_w as u32,
            final_h as u32,
            options.target_width,
            options.target_height,
        )?;
        if (target_w, target_h) != (final_w as u32, final_h as u32) {
            dyn_out = dyn_out.resize_exact(target_w, target_h, FilterType::Lanczos3);
        }
        prof.cpu_secs += tc.elapsed().as_secs_f64();

        prof.peak_memory_bytes = get_peak_memory();
        let active_mem = get_active_memory();
        clear_cache();

        let report = UpscaleReport {
            input_size: (orig_w, orig_h),
            output_size: dyn_out.dimensions(),
            upscale_factor: factor,
            timestep,
            tiles: total_tiles,
            passes: 1,
            elapsed_secs: run_start.elapsed().as_secs_f64(),
            active_memory_bytes: active_mem,
            profile: options.profile.then_some(prof),
        };

        Ok((dyn_out, report))
    }

    /// Super-resolve an encoded image byte buffer and return encoded output bytes.
    pub fn upscale_bytes(
        &self,
        input_bytes: &[u8],
        output_format: ImageFormat,
        options: &UpscaleOptions,
        progress: Option<&mut dyn FnMut(TileProgress)>,
    ) -> Result<(Vec<u8>, UpscaleReport)> {
        let reader = ImageReader::new(std::io::Cursor::new(input_bytes)).with_guessed_format()?;
        let mut decoder = reader.into_decoder()?;
        let orientation = decoder.orientation().ok();
        let icc_profile = decoder.icc_profile().ok().flatten();
        let mut img = DynamicImage::from_decoder(decoder)?;
        if let Some(orient) = orientation {
            img.apply_orientation(orient);
        }
        let (out_img, report) = self.upscale_dynamic_image(&img, options, progress)?;
        let out_bytes = encode_image_bytes(
            &out_img,
            output_format,
            options.quality,
            icc_profile.as_deref(),
        )?;
        Ok((out_bytes, report))
    }

    /// Read an image from `input` (applying EXIF orientation and preserving ICC/alpha),
    /// super-resolve it, and save to `output`.
    pub fn upscale_file(
        &self,
        input: &Path,
        output: &Path,
        options: &UpscaleOptions,
        progress: Option<&mut dyn FnMut(TileProgress)>,
    ) -> Result<UpscaleReport> {
        let reader = ImageReader::open(input)?.with_guessed_format()?;
        let mut decoder = reader.into_decoder()?;
        let orientation = decoder.orientation().ok();
        let icc_profile = decoder.icc_profile().ok().flatten();
        let mut img = DynamicImage::from_decoder(decoder)?;
        if let Some(orient) = orientation {
            img.apply_orientation(orient);
        }

        let (out_img, report) = self.upscale_dynamic_image(&img, options, progress)?;
        save_dynamic_image(&out_img, output, options.quality, icc_profile.as_deref())?;
        Ok(report)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::kandinsky_dit::KandinskySrTransformerConfig;
    use crate::vae::AutoencoderKlConfig;
    use image::{Rgba, RgbaImage};

    pub(crate) fn tiny_pipeline() -> KandinskyImageSrPipeline {
        let vae_cfg = AutoencoderKlConfig {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 2,
            block_out_channels: vec![4, 8],
            layers_per_block: 1,
            norm_num_groups: 4,
            scaling_factor: 0.5,
            shift_factor: None,
            mid_block_add_attention: true,
            use_quant_conv: false,
            use_post_quant_conv: false,
            act_fn: "silu".to_string(),
        };
        let vae_weights = crate::vae::tests::synthetic_tiny_vae_weights(&vae_cfg);
        let vae = AutoencoderKl::from_weights(vae_cfg, vae_weights, Dtype::Float32).unwrap();

        let dit_cfg = KandinskySrTransformerConfig {
            in_visual_dim: 2,
            out_visual_dim: 2,
            time_dim: 4,
            patch_size: [1, 2, 2],
            model_dim: 16,
            ff_dim: 32,
            num_visual_blocks: 1,
            axes_dims: [2, 2, 4],
            visual_cond: false,
            attention_type: "regular".to_string(),
            baked_timesteps: vec![0.05, 0.15, 0.244],
            baked_latent_size: Some(4),
            baked_visual_modulation: Some(true),
            pmetal_quantization: None,
        };
        let dit_weights =
            crate::kandinsky_dit::tests::synthetic_tiny_transformer_weights(&dit_cfg, true);
        let dit = KandinskyImageSrTransformer::from_weights(
            dit_cfg,
            dit_weights,
            Dtype::Float32,
            QuantizationMode::None,
        )
        .unwrap();

        let pipe_cfg = PipelineConfig {
            tile_size: 8,
            ..PipelineConfig::default()
        };
        KandinskyImageSrPipeline::from_parts(pipe_cfg, dit, vae)
    }

    #[test]
    fn pipeline_x1_x2_x4_padding_and_multi_tile() {
        let pipe = tiny_pipeline();

        let small = DynamicImage::ImageRgb8(RgbImage::from_pixel(6, 5, image::Rgb([128, 64, 32])));
        let (out1, rep1) = pipe
            .upscale_image(
                &small,
                &UpscaleOptions {
                    upscale_factor: 1,
                    ..UpscaleOptions::default()
                },
                None,
            )
            .unwrap();
        assert_eq!(out1.dimensions(), (6, 5));
        assert_eq!(rep1.tiles, 1);

        let (out2, rep2) = pipe
            .upscale_image(
                &small,
                &UpscaleOptions {
                    upscale_factor: 2,
                    creativity: Some(4),
                    ..UpscaleOptions::default()
                },
                None,
            )
            .unwrap();
        assert_eq!(out2.dimensions(), (12, 10));
        assert_eq!(rep2.tiles, 4);

        let (out4, rep4) = pipe
            .upscale_image(
                &small,
                &UpscaleOptions {
                    upscale_factor: 4,
                    ..UpscaleOptions::default()
                },
                None,
            )
            .unwrap();
        assert_eq!(out4.dimensions(), (24, 20));
        assert!(rep4.tiles >= 9);
    }

    #[test]
    fn staged_profiled_rgba_and_save_quantized_work() {
        let pipe = tiny_pipeline();
        let rgba =
            DynamicImage::ImageRgba8(RgbaImage::from_pixel(6, 5, Rgba([100, 150, 200, 128])));

        let (out_dyn, rep) = pipe
            .upscale_dynamic_image(
                &rgba,
                &UpscaleOptions {
                    upscale_factor: 2,
                    creativity: Some(4),
                    color_fix: ColorFix::Wavelet,
                    staged: true,
                    profile: true,
                    bit_depth: BitDepth::Bits16,
                    ..UpscaleOptions::default()
                },
                None,
            )
            .unwrap();
        assert_eq!(out_dyn.dimensions(), (12, 10));
        assert!(matches!(out_dyn, DynamicImage::ImageRgba16(_)));
        assert!(rep.profile.is_some());

        let (out_sync, _) = pipe
            .upscale_dynamic_image(
                &rgba,
                &UpscaleOptions {
                    upscale_factor: 2,
                    creativity: Some(4),
                    color_fix: ColorFix::Wavelet,
                    staged: false,
                    profile: false,
                    bit_depth: BitDepth::Bits16,
                    ..UpscaleOptions::default()
                },
                None,
            )
            .unwrap();
        assert_eq!(out_sync.dimensions(), (12, 10));
        let dyn_rgba = out_dyn.as_rgba16().expect("16-bit RGBA dynamic output");
        let sync_rgba = out_sync.as_rgba16().expect("16-bit RGBA sync output");
        assert_eq!(
            dyn_rgba.as_raw(),
            sync_rgba.as_raw(),
            "staged and synchronous paths must produce identical pixels and alpha"
        );
        assert!(
            dyn_rgba
                .pixels()
                .all(|p| ((p[3] as f32 / 65535.0) - (128.0 / 255.0)).abs() < 1e-2),
            "upscaled alpha channel must preserve input alpha"
        );

        let tmp = tempfile::tempdir().unwrap();
        pipe.save_quantized(tmp.path()).unwrap();
        let reloaded =
            KandinskyImageSrPipeline::from_dir(tmp.path(), QuantizationMode::None).unwrap();
        let (out_re, _) = reloaded
            .upscale_image(
                &rgba,
                &UpscaleOptions {
                    upscale_factor: 2,
                    creativity: Some(4),
                    ..UpscaleOptions::default()
                },
                None,
            )
            .unwrap();
        assert_eq!(out_re.dimensions(), (12, 10));
    }

    #[test]
    fn resolve_timestep_rejects_conflicting_or_invalid_inputs() {
        let pipe = tiny_pipeline();
        assert!(pipe.resolve_timestep(4, Some(0.244), Some(4)).is_err());
        assert!(pipe.resolve_timestep(4, None, Some(9)).is_err());
        assert!(pipe.resolve_timestep(4, Some(0.123), None).is_err());
        assert!((pipe.resolve_timestep(1, None, Some(4)).unwrap() - 0.05).abs() < 1e-6);
    }

    #[test]
    fn recursive_passes_compound_and_zero_rejected() {
        let pipe = tiny_pipeline();
        let src = DynamicImage::ImageRgb8(RgbImage::from_pixel(6, 5, image::Rgb([90, 140, 210])));
        assert!(
            pipe.upscale_dynamic_image(
                &src,
                &UpscaleOptions {
                    upscale_factor: 2,
                    recursive_passes: 0,
                    ..UpscaleOptions::default()
                },
                None,
            )
            .is_err()
        );

        let mut seen_passes = Vec::new();
        let mut cb = |p: TileProgress| seen_passes.push((p.pass_index, p.total_passes));
        let (out, rep) = pipe
            .upscale_dynamic_image(
                &src,
                &UpscaleOptions {
                    upscale_factor: 2,
                    creativity: Some(4),
                    recursive_passes: 2,
                    profile: true,
                    ..UpscaleOptions::default()
                },
                Some(&mut cb),
            )
            .unwrap();
        assert_eq!(rep.input_size, (6, 5));
        assert_eq!(rep.output_size, (24, 20));
        assert_eq!(out.dimensions(), (24, 20));
        assert_eq!(rep.passes, 2);
        assert!(rep.tiles >= 2);
        assert!(rep.profile.is_some());
        assert_eq!(seen_passes.first().copied(), Some((1, 2)));
        assert_eq!(seen_passes.last().copied(), Some((2, 2)));
    }

    #[test]
    fn hybrid_diffusers_gguf_bundle_and_direct_file_autoload_packed_q8() {
        use pmetal_gguf::{GgmlType, GgufBuilder, quantize};

        let pipe = tiny_pipeline();
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();

        // Write standard Diffusers bundle shell + VAE safetensors, leaving transformer/ with only config.json.
        pipe.save_quantized(root).unwrap();
        let st_path = root
            .join("transformer")
            .join("diffusion_pytorch_model.safetensors");
        std::fs::remove_file(&st_path).unwrap();

        // Write a tiny Q8_0 GGUF of the transformer at bundle root.
        let dit_cfg: KandinskySrTransformerConfig = serde_json::from_str(
            &std::fs::read_to_string(root.join("transformer").join("config.json")).unwrap(),
        )
        .unwrap();
        let dit_tensors =
            crate::kandinsky_dit::tests::synthetic_tiny_transformer_weights(&dit_cfg, true);
        let mut builder = GgufBuilder::with_model("kandinsky-imagesr", "tiny");
        for (name, arr) in &dit_tensors {
            let f32_arr = arr.as_dtype(Dtype::Float32.as_i32());
            f32_arr.eval();
            let gguf_dims: Vec<u64> = arr.shape().iter().map(|&d| d as u64).collect();
            let host = f32_arr.as_slice::<f32>();
            if name.ends_with(".weight") && gguf_dims.len() == 2 && gguf_dims[1].is_multiple_of(32)
            {
                let q8 = quantize::quantize_tensor(host, GgmlType::Q8_0, 32, None).unwrap();
                builder.add_raw_tensor(name.as_str(), gguf_dims, GgmlType::Q8_0, q8);
            } else {
                builder.add_f32_tensor(name.as_str(), gguf_dims, host.to_vec());
            }
        }
        let gguf_path = root.join("Kandinsky-tiny-Q8_0.gguf");
        builder.write_file(&gguf_path).unwrap();

        let src = DynamicImage::ImageRgb8(RgbImage::from_pixel(6, 5, image::Rgb([110, 120, 130])));

        // 1. Loading the hybrid directory auto-detects the root GGUF (no explicit flag needed).
        let auto_pipe = KandinskyImageSrPipeline::from_dir(root, QuantizationMode::None).unwrap();
        let (out1, _) = auto_pipe
            .upscale_image(
                &src,
                &UpscaleOptions {
                    upscale_factor: 2,
                    creativity: Some(4),
                    ..UpscaleOptions::default()
                },
                None,
            )
            .unwrap();
        assert_eq!(out1.dimensions(), (12, 10));

        // 2. Passing the .gguf file directly resolves the sibling bundle & VAE automatically.
        let file_pipe =
            KandinskyImageSrPipeline::from_dir(&gguf_path, QuantizationMode::None).unwrap();
        let (out2, _) = file_pipe
            .upscale_image(
                &src,
                &UpscaleOptions {
                    upscale_factor: 2,
                    creativity: Some(4),
                    ..UpscaleOptions::default()
                },
                None,
            )
            .unwrap();
        assert_eq!(out2.dimensions(), (12, 10));
    }
}
