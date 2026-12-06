//! Diffusers-compatible tiled super-resolution pipeline for Kandinsky ImageSR 2.0.

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use image::{DynamicImage, ImageDecoder, ImageReader, RgbImage};
use pmetal_runtime::compat::{Array, Dtype, ops};
use pmetal_runtime::inline_array::{clear_cache, get_active_memory, reset_peak_memory};
use serde::{Deserialize, Serialize};

use crate::error::{ImageError, Result};
use crate::kandinsky_dit::{KandinskyImageSrTransformer, QuantizationMode};
use crate::tiling::{
    bicubic_resize_rgb_f32, boundary_aware_window, pad_to_min_tile_rgb, tile_positions,
};
use crate::vae::AutoencoderKl;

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
}

impl Default for UpscaleOptions {
    fn default() -> Self {
        Self {
            upscale_factor: 4,
            creativity: None,
            one_step_t: None,
            tile_size: None,
            overlap: None,
        }
    }
}

/// Per-tile progress notification passed to caller callbacks.
#[derive(Debug, Clone, Copy)]
pub struct TileProgress {
    /// 1-based index of the completed tile.
    pub tile_index: usize,
    /// Total number of tiles in the grid.
    pub total_tiles: usize,
    /// Tile evaluation time in seconds.
    pub elapsed_secs: f64,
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
    /// Number of tiles evaluated.
    pub tiles: usize,
    /// Total inference wall-clock duration in seconds (excluding disk write).
    pub elapsed_secs: f64,
    /// Active MLX GPU memory reported after the last tile, in bytes.
    pub active_memory_bytes: usize,
}

/// Kandinsky ImageSR 2.0 tiled inference pipeline backed by MLX.
#[derive(Debug)]
pub struct KandinskyImageSrPipeline {
    config: PipelineConfig,
    transformer: KandinskyImageSrTransformer,
    vae: AutoencoderKl,
}

impl KandinskyImageSrPipeline {
    /// Load a Kandinsky ImageSR Diffusers bundle directory containing `model_index.json`,
    /// `transformer/`, and `vae/`.
    pub fn from_dir(model_dir: &Path, quantize: QuantizationMode) -> Result<Self> {
        let index_path = model_dir.join("model_index.json");
        let config: PipelineConfig = if index_path.is_file() {
            serde_json::from_str(&std::fs::read_to_string(&index_path)?)?
        } else {
            return Err(ImageError::InvalidConfig(format!(
                "missing model_index.json in {}",
                model_dir.display()
            )));
        };

        let transformer_dir = model_dir.join("transformer");
        let vae_dir = model_dir.join("vae");
        if !transformer_dir.is_dir() {
            return Err(ImageError::InvalidConfig(format!(
                "missing transformer directory in {}",
                model_dir.display()
            )));
        }
        if !vae_dir.is_dir() {
            return Err(ImageError::InvalidConfig(format!(
                "missing vae directory in {}",
                model_dir.display()
            )));
        }

        let transformer =
            KandinskyImageSrTransformer::from_dir(&transformer_dir, Dtype::Bfloat16, quantize)?;
        let vae = AutoencoderKl::from_dir(&vae_dir, Dtype::Bfloat16)?;

        Ok(Self {
            config,
            transformer,
            vae,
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
        }
    }

    /// Return pipeline configuration.
    pub fn config(&self) -> &PipelineConfig {
        &self.config
    }

    /// Resolve the flow timestep from `upscale_factor`, optional `one_step_t`, and optional
    /// calibrated `creativity` (`0..=8`), validating against baked transformer timesteps.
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

        if !(0.0 < timestep && timestep < 1.0) {
            return Err(ImageError::InvalidInput(format!(
                "one_step_t must lie in (0, 1), got {timestep}"
            )));
        }

        // Validate against the transformer's baked timestep table.
        self.transformer.timestep_index(timestep)?;
        Ok(timestep)
    }

    fn infer_tile(
        &self,
        tile_rgb_f32: &[f32],
        tile_size: usize,
        timestep: f32,
    ) -> Result<Vec<f32>> {
        let pixels =
            Array::from_f32_slice(tile_rgb_f32, &[1, tile_size as i32, tile_size as i32, 3]);

        // Normalize [0, 1] -> [-1, 1] for FLUX AutoencoderKL.
        let vae_in = pixels
            .multiply(&Array::from_f32(2.0))
            .subtract(&Array::from_f32(1.0));
        let scaling = self.vae.config().scaling_factor;
        let lq = self
            .vae
            .encode_mode(&vae_in)?
            .as_dtype(Dtype::Float32.as_i32())
            .multiply(&Array::from_f32(scaling));

        // Transformer takes [B, T=1, H_lat, W_lat, C_in].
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

        let corrected = lq.subtract(&pred.multiply(&Array::from_f32(timestep)));
        let scaled = corrected.divide(&Array::from_f32(scaling));
        let decoded = self.vae.decode(&scaled)?.as_dtype(Dtype::Float32.as_i32());

        let zero = Array::from_f32(0.0);
        let one = Array::from_f32(1.0);
        let neg_one = Array::from_f32(-1.0);
        let half = Array::from_f32(0.5);
        let out = ops::clip(&decoded, Some(&neg_one), Some(&one))
            .add(&one)
            .multiply(&half);
        let out = ops::clip(&out, Some(&zero), Some(&one));
        out.eval();

        let host = out.as_slice::<f32>().to_vec();
        clear_cache();
        Ok(host)
    }

    /// Super-resolve an in-memory image according to `options`.
    pub fn upscale_image(
        &self,
        img: &DynamicImage,
        options: &UpscaleOptions,
        mut progress: Option<&mut dyn FnMut(TileProgress)>,
    ) -> Result<(RgbImage, UpscaleReport)> {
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

        let rgb8 = img.to_rgb8();
        let orig_w = rgb8.width() as usize;
        let orig_h = rgb8.height() as usize;
        if orig_w == 0 || orig_h == 0 {
            return Err(ImageError::InvalidInput(
                "input image must have non-zero width and height".to_string(),
            ));
        }

        let src_f32: Vec<f32> = rgb8
            .as_raw()
            .iter()
            .map(|&b| f32::from(b) / 255.0)
            .collect();

        let lq_tile = tile_size / factor as usize;
        let stride = ((lq_tile as f32) * (1.0 - overlap)).floor().max(1.0) as usize;
        let (padded, pad_h, pad_w) = pad_to_min_tile_rgb(&src_f32, orig_h, orig_w, lq_tile);

        let tops = tile_positions(pad_h, lq_tile, stride);
        let lefts = tile_positions(pad_w, lq_tile, stride);
        let total_tiles = tops.len() * lefts.len();

        let out_pad_h = pad_h * factor as usize;
        let out_pad_w = pad_w * factor as usize;
        let mut accum = vec![0.0f32; out_pad_h * out_pad_w * 3];
        let mut weights = vec![0.0f32; out_pad_h * out_pad_w];

        let run_start = Instant::now();
        reset_peak_memory();

        let mut tile_idx = 0usize;
        for (row_idx, &top) in tops.iter().enumerate() {
            for (col_idx, &left) in lefts.iter().enumerate() {
                let tile_start = Instant::now();
                tile_idx += 1;

                // Crop HWC tile [lq_tile, lq_tile, 3]
                let mut lq_crop = Vec::with_capacity(lq_tile * lq_tile * 3);
                for r in top..(top + lq_tile) {
                    let row_start = (r * pad_w + left) * 3;
                    lq_crop.extend_from_slice(&padded[row_start..row_start + lq_tile * 3]);
                }

                let hr_tile_input = if factor == 1 {
                    lq_crop
                } else {
                    bicubic_resize_rgb_f32(&lq_crop, lq_tile, lq_tile, tile_size, tile_size)
                };

                let predicted = self.infer_tile(&hr_tile_input, tile_size, timestep)?;
                let window = boundary_aware_window(
                    tile_size,
                    tile_size,
                    row_idx == 0,
                    row_idx + 1 == tops.len(),
                    col_idx == 0,
                    col_idx + 1 == lefts.len(),
                );

                let top_hr = top * factor as usize;
                let left_hr = left * factor as usize;
                for r in 0..tile_size {
                    let dst_r = top_hr + r;
                    let w_row = &window[r * tile_size..(r + 1) * tile_size];
                    let p_row = &predicted[r * tile_size * 3..(r + 1) * tile_size * 3];
                    let a_row = &mut accum[(dst_r * out_pad_w + left_hr) * 3
                        ..(dst_r * out_pad_w + left_hr + tile_size) * 3];
                    let wt_row = &mut weights
                        [dst_r * out_pad_w + left_hr..dst_r * out_pad_w + left_hr + tile_size];

                    for c in 0..tile_size {
                        let w = w_row[c];
                        wt_row[c] += w;
                        let o = c * 3;
                        a_row[o] += p_row[o] * w;
                        a_row[o + 1] += p_row[o + 1] * w;
                        a_row[o + 2] += p_row[o + 2] * w;
                    }
                }

                if let Some(cb) = progress.as_mut() {
                    cb(TileProgress {
                        tile_index: tile_idx,
                        total_tiles,
                        elapsed_secs: tile_start.elapsed().as_secs_f64(),
                    });
                }
            }
        }

        let final_w = orig_w * factor as usize;
        let final_h = orig_h * factor as usize;
        let mut out_bytes = Vec::with_capacity(final_h * final_w * 3);
        for r in 0..final_h {
            let row_base = r * out_pad_w;
            for c in 0..final_w {
                let inv_w = 1.0 / weights[row_base + c].max(1e-6);
                let idx = (row_base + c) * 3;
                out_bytes.push((accum[idx] * inv_w * 255.0).clamp(0.0, 255.0) as u8);
                out_bytes.push((accum[idx + 1] * inv_w * 255.0).clamp(0.0, 255.0) as u8);
                out_bytes.push((accum[idx + 2] * inv_w * 255.0).clamp(0.0, 255.0) as u8);
            }
        }

        let out_img =
            RgbImage::from_raw(final_w as u32, final_h as u32, out_bytes).ok_or_else(|| {
                ImageError::InvalidInput("failed to assemble output image".to_string())
            })?;

        let report = UpscaleReport {
            input_size: (orig_w as u32, orig_h as u32),
            output_size: (final_w as u32, final_h as u32),
            upscale_factor: factor,
            timestep,
            tiles: total_tiles,
            elapsed_secs: run_start.elapsed().as_secs_f64(),
            active_memory_bytes: get_active_memory(),
        };

        Ok((out_img, report))
    }

    /// Read an image from `input` (applying EXIF orientation), super-resolve it, and save
    /// the RGB output to `output`.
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
        let mut img = DynamicImage::from_decoder(decoder)?;
        if let Some(orient) = orientation {
            img.apply_orientation(orient);
        }

        let (out_img, report) = self.upscale_image(&img, options, progress)?;
        if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        out_img.save(output)?;
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kandinsky_dit::KandinskySrTransformerConfig;
    use crate::vae::AutoencoderKlConfig;

    fn tiny_pipeline() -> KandinskyImageSrPipeline {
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

        // Small input (5x6) requires replicate padding to 8x8 for x1, then crop back to 5x6.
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

        // Multi-tile x2 on 6x5 -> 12x10.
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

        // x4 on 6x5 -> 24x20.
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
    fn resolve_timestep_rejects_conflicting_or_invalid_inputs() {
        let pipe = tiny_pipeline();
        assert!(pipe.resolve_timestep(4, Some(0.244), Some(4)).is_err());
        assert!(pipe.resolve_timestep(4, None, Some(9)).is_err());
        assert!(pipe.resolve_timestep(4, Some(0.123), None).is_err());
        assert!((pipe.resolve_timestep(1, None, Some(4)).unwrap() - 0.05).abs() < 1e-6);
    }
}
