//! FLUX.1 Text-to-Image and Image-to-Image flow-matching pipeline.
//!
//! Combines [`AutoencoderKl`] (honoring FLUX `shift_factor` + `scaling_factor` with
//! automatic tiled encode/decode above resolution thresholds), [`FluxTransformer2D`]
//! (with optional TeaCache / first-block step caching), and [`FlowMatchEulerDiscreteScheduler`].

use std::path::Path;
use std::time::Instant;

use image::{DynamicImage, GenericImageView, RgbImage};
use pmetal_runtime::compat::{Array, Dtype};
use pmetal_runtime::inline_array::clear_cache;

use crate::common::deterministic_gaussian_noise;
use crate::error::{ImageError, Result};
use crate::flux_dit::{FluxStepCache, FluxTransformer2D};
use crate::kandinsky_dit::QuantizationMode;
use crate::lora::LoraSpec;
use crate::scheduler::{
    FlowMatchEulerDiscreteConfig, FlowMatchEulerDiscreteScheduler, calculate_dynamic_shift,
};
use crate::text_encoders::{ClipTextModel, T5EncoderModel};
use crate::vae::AutoencoderKl;
use crate::weights::{find_gguf_file, resolve_bundle_dir_and_gguf, resolve_safetensors_files};

const DEFAULT_VAE_TILE_THRESHOLD_PX: u32 = 1024;
const DEFAULT_VAE_TILE_SIZE_PX: u32 = 512;
const DEFAULT_VAE_TILE_OVERLAP_PX: u32 = 64;

/// Parameters controlling a FLUX.1 generation run from pre-computed text embeddings.
#[derive(Debug, Clone)]
pub struct FluxGenerationOptions {
    /// Output image width in pixels (must be divisible by `vae_scale * 2 = 16`).
    pub width: u32,
    /// Output image height in pixels (must be divisible by `vae_scale * 2 = 16`).
    pub height: u32,
    /// Number of Euler flow-matching denoising steps (`4` for schnell, `20..50` for dev).
    pub num_inference_steps: usize,
    /// Embedded CFG distillation scale (`3.5` for dev; ignored when `guidance_embeds = false`).
    pub guidance_scale: f32,
    /// Deterministic RNG seed.
    pub seed: u64,
}

impl Default for FluxGenerationOptions {
    fn default() -> Self {
        Self {
            width: 1024,
            height: 1024,
            num_inference_steps: 4,
            guidance_scale: 3.5,
            seed: 42,
        }
    }
}

/// Per-step denoising progress emitted by [`FluxPipeline`].
#[derive(Debug, Clone, Copy)]
pub struct FluxStepProgress {
    /// 1-based index of the completed step.
    pub step: usize,
    /// Total number of denoising steps scheduled for this run.
    pub total_steps: usize,
    /// Current flow-matching timestep (`0..=1000`).
    pub timestep: f32,
    /// Whether this step reused the cached first-block / TeaCache tail residual.
    pub cache_hit: bool,
    /// Wall-clock duration of this step in seconds.
    pub elapsed_secs: f64,
}

/// Pack VAE latents `[B, H, W, C]` via `2x2` spatial unshuffle into `[B, (H/2)*(W/2), C*4]`.
pub fn pack_latents_2x2(latents: &Array) -> Array {
    let s = latents.shape();
    let b = s[0];
    let h = s[1];
    let w = s[2];
    let c = s[3];
    latents
        .reshape(&[b, h / 2, 2, w / 2, 2, c])
        .transpose_axes(&[0, 1, 3, 2, 4, 5])
        .reshape(&[b, (h / 2) * (w / 2), c * 4])
}

/// Unpack FLUX transformer tokens `[B, (H/2)*(W/2), C*4]` back into VAE latents `[B, H, W, C]`.
pub fn unpack_latents_2x2(tokens: &Array, lat_h: i32, lat_w: i32) -> Array {
    let b = tokens.dim(0);
    let c = tokens.dim(2) / 4;
    tokens
        .reshape(&[b, lat_h / 2, lat_w / 2, 2, 2, c])
        .transpose_axes(&[0, 1, 3, 2, 4, 5])
        .reshape(&[b, lat_h, lat_w, c])
}

/// FLUX.1 Diffusers latent flow-matching pipeline (`t2i` & `img2img`).
#[derive(Debug)]
pub struct FluxPipeline {
    vae: AutoencoderKl,
    transformer: FluxTransformer2D,
    scheduler: FlowMatchEulerDiscreteScheduler,
    text_encoder: Option<ClipTextModel>,
    text_encoder_2: Option<T5EncoderModel>,
    vae_tile_threshold_px: u32,
    vae_tile_size_px: u32,
    vae_tile_overlap_px: u32,
    teacache_threshold: Option<f32>,
}

impl FluxPipeline {
    /// Load a FLUX.1 Diffusers bundle (`vae/`, `transformer/`, `scheduler/`, and optional
    /// `text_encoder/` + `text_encoder_2/`).
    pub fn from_dir(
        model_dir: &Path,
        quantize: QuantizationMode,
        transformer_gguf: Option<&Path>,
        loras: &[LoraSpec],
    ) -> Result<Self> {
        let (resolved_dir, mut inferred_gguf) =
            resolve_bundle_dir_and_gguf(model_dir, transformer_gguf).unwrap_or_else(|| {
                (
                    model_dir.to_path_buf(),
                    transformer_gguf.map(Path::to_path_buf),
                )
            });
        let transformer_dir = resolved_dir.join("transformer");
        if inferred_gguf.is_none() && resolve_safetensors_files(&transformer_dir).is_err() {
            inferred_gguf = find_gguf_file(&resolved_dir)?;
        }
        let vae = AutoencoderKl::from_dir(&resolved_dir.join("vae"), Dtype::Bfloat16)?;
        let transformer = FluxTransformer2D::from_dir(
            &transformer_dir,
            Dtype::Bfloat16,
            quantize,
            inferred_gguf.as_deref(),
            loras,
        )?;
        let sched_path = resolved_dir.join("scheduler").join("scheduler_config.json");
        let sched_cfg: FlowMatchEulerDiscreteConfig = if sched_path.is_file() {
            serde_json::from_str(&std::fs::read_to_string(&sched_path)?)?
        } else {
            FlowMatchEulerDiscreteConfig::default()
        };

        let clip_dir = resolved_dir.join("text_encoder");
        let text_encoder = if clip_dir.join("config.json").is_file() {
            let tok = resolved_dir.join("tokenizer").join("tokenizer.json");
            Some(ClipTextModel::from_dir(
                &clip_dir,
                tok.is_file().then_some(tok.as_path()),
                QuantizationMode::None,
            )?)
        } else {
            None
        };

        let t5_dir = resolved_dir.join("text_encoder_2");
        let text_encoder_2 = if t5_dir.join("config.json").is_file() {
            let tok = resolved_dir.join("tokenizer_2").join("tokenizer.json");
            let max_seq_len = if transformer.config().guidance_embeds {
                512
            } else {
                256
            };
            Some(T5EncoderModel::from_dir(
                &t5_dir,
                tok.is_file().then_some(tok.as_path()),
                max_seq_len,
                quantize,
            )?)
        } else {
            None
        };

        Ok(Self {
            vae,
            transformer,
            scheduler: FlowMatchEulerDiscreteScheduler::new(sched_cfg),
            text_encoder,
            text_encoder_2,
            vae_tile_threshold_px: DEFAULT_VAE_TILE_THRESHOLD_PX,
            vae_tile_size_px: DEFAULT_VAE_TILE_SIZE_PX,
            vae_tile_overlap_px: DEFAULT_VAE_TILE_OVERLAP_PX,
            teacache_threshold: None,
        })
    }

    /// Construct from pre-built components (useful in unit tests).
    pub fn from_parts(
        vae: AutoencoderKl,
        transformer: FluxTransformer2D,
        scheduler: FlowMatchEulerDiscreteScheduler,
    ) -> Self {
        Self {
            vae,
            transformer,
            scheduler,
            text_encoder: None,
            text_encoder_2: None,
            vae_tile_threshold_px: DEFAULT_VAE_TILE_THRESHOLD_PX,
            vae_tile_size_px: DEFAULT_VAE_TILE_SIZE_PX,
            vae_tile_overlap_px: DEFAULT_VAE_TILE_OVERLAP_PX,
            teacache_threshold: None,
        }
    }

    /// Attach CLIP-L (`text_encoder`) and T5-XXL (`text_encoder_2`) encoders for end-to-end
    /// text-prompt generation.
    pub fn with_text_encoders(
        mut self,
        text_encoder: ClipTextModel,
        text_encoder_2: T5EncoderModel,
    ) -> Self {
        self.text_encoder = Some(text_encoder);
        self.text_encoder_2 = Some(text_encoder_2);
        self
    }

    /// Configure automatic tiled VAE encode/decode threshold (`0` disables tiling).
    pub fn with_vae_tiling(mut self, threshold_px: u32, tile_px: u32, overlap_px: u32) -> Self {
        self.vae_tile_threshold_px = threshold_px;
        self.vae_tile_size_px = tile_px;
        self.vae_tile_overlap_px = overlap_px;
        self
    }

    /// Enable or disable TeaCache / first-block step residual caching.
    pub fn with_teacache(mut self, threshold: Option<f32>) -> Self {
        self.teacache_threshold = threshold.filter(|&v| v.is_finite() && v > 0.0);
        self
    }

    /// Whether both CLIP-L and T5-XXL text encoders are loaded.
    pub fn has_text_encoders(&self) -> bool {
        self.text_encoder.is_some() && self.text_encoder_2.is_some()
    }

    /// Drop CLIP-L and T5-XXL text encoder weights and release cached GPU buffers.
    pub fn unload_text_encoders(&mut self) {
        self.text_encoder = None;
        self.text_encoder_2 = None;
        clear_cache();
    }

    /// Encode a text prompt using CLIP-L (pooled) and T5-XXL (`prompt_embeds`).
    pub fn encode_prompt(&self, prompt: &str) -> Result<(Array, Array)> {
        let clip = self.text_encoder.as_ref().ok_or_else(|| {
            ImageError::InvalidConfig(
                "FLUX text_encoder (CLIP-L) is not loaded; load a full Diffusers bundle or pass precomputed embeddings".to_string(),
            )
        })?;
        let t5 = self.text_encoder_2.as_ref().ok_or_else(|| {
            ImageError::InvalidConfig(
                "FLUX text_encoder_2 (T5-XXL) is not loaded; load a full Diffusers bundle or pass precomputed embeddings".to_string(),
            )
        })?;
        let (_clip_hidden, pooled) = clip.encode_prompt(prompt)?;
        let (prompt_embeds, _mask) = t5.encode_prompt(prompt)?;
        prompt_embeds.eval();
        pooled.eval();
        Ok((prompt_embeds, pooled))
    }

    /// Encode a text prompt and immediately unload CLIP-L and T5-XXL to reclaim memory
    /// before denoising and VAE decode.
    pub fn encode_prompt_staged(&mut self, prompt: &str) -> Result<(Array, Array)> {
        let embeds = self.encode_prompt(prompt)?;
        self.unload_text_encoders();
        Ok(embeds)
    }

    /// Text-to-image generation directly from a text `prompt`.
    pub fn generate(&self, prompt: &str, opts: &FluxGenerationOptions) -> Result<RgbImage> {
        self.generate_with_progress(prompt, opts, None)
    }

    /// Text-to-image generation with optional per-step progress callback.
    pub fn generate_with_progress(
        &self,
        prompt: &str,
        opts: &FluxGenerationOptions,
        progress: Option<&mut dyn FnMut(FluxStepProgress)>,
    ) -> Result<RgbImage> {
        let (prompt_embeds, pooled) = self.encode_prompt(prompt)?;
        self.generate_from_embeddings_with_progress(&prompt_embeds, &pooled, opts, progress)
    }

    /// Staged text-to-image generation that unloads text encoders immediately after
    /// encoding `prompt` to reduce peak unified memory usage.
    pub fn generate_staged(
        &mut self,
        prompt: &str,
        opts: &FluxGenerationOptions,
        progress: Option<&mut dyn FnMut(FluxStepProgress)>,
    ) -> Result<RgbImage> {
        let (prompt_embeds, pooled) = self.encode_prompt_staged(prompt)?;
        self.generate_from_embeddings_with_progress(&prompt_embeds, &pooled, opts, progress)
    }

    /// Text-conditioned image-to-image editing directly from `init_image` and a `prompt`.
    pub fn img2img(
        &self,
        init_image: &DynamicImage,
        prompt: &str,
        strength: f32,
        opts: &FluxGenerationOptions,
    ) -> Result<RgbImage> {
        self.img2img_with_progress(init_image, prompt, strength, opts, None)
    }

    /// Text-conditioned image-to-image editing with optional per-step progress callback.
    pub fn img2img_with_progress(
        &self,
        init_image: &DynamicImage,
        prompt: &str,
        strength: f32,
        opts: &FluxGenerationOptions,
        progress: Option<&mut dyn FnMut(FluxStepProgress)>,
    ) -> Result<RgbImage> {
        let (prompt_embeds, pooled) = self.encode_prompt(prompt)?;
        self.img2img_from_embeddings_with_progress(
            init_image,
            &prompt_embeds,
            &pooled,
            strength,
            opts,
            progress,
        )
    }

    /// Staged image-to-image editing that unloads text encoders immediately after
    /// encoding `prompt` to reduce peak unified memory usage.
    pub fn img2img_staged(
        &mut self,
        init_image: &DynamicImage,
        prompt: &str,
        strength: f32,
        opts: &FluxGenerationOptions,
        progress: Option<&mut dyn FnMut(FluxStepProgress)>,
    ) -> Result<RgbImage> {
        let (prompt_embeds, pooled) = self.encode_prompt_staged(prompt)?;
        self.img2img_from_embeddings_with_progress(
            init_image,
            &prompt_embeds,
            &pooled,
            strength,
            opts,
            progress,
        )
    }

    /// Load an input image from disk and run [`Self::img2img`].
    pub fn img2img_file(
        &self,
        init_image_path: &Path,
        prompt: &str,
        strength: f32,
        opts: &FluxGenerationOptions,
    ) -> Result<RgbImage> {
        let init_image = image::open(init_image_path)?;
        self.img2img(&init_image, prompt, strength, opts)
    }

    fn should_tile_vae(&self, px_h: u32, px_w: u32) -> bool {
        self.vae_tile_threshold_px > 0 && px_h.max(px_w) > self.vae_tile_threshold_px
    }

    fn aligned_tile_params(&self, vae_scale: usize) -> (usize, usize) {
        let scale = vae_scale.max(1);
        let raw_tile = (self.vae_tile_size_px as usize).max(scale);
        let tile_px = (raw_tile / scale) * scale;
        let raw_ov = (self.vae_tile_overlap_px as usize).min(tile_px.saturating_sub(scale));
        let overlap_px = (raw_ov / scale) * scale;
        (tile_px.max(scale), overlap_px)
    }

    fn decode_packed_latents_rgb(
        &self,
        tokens: &Array,
        lat_h: usize,
        lat_w: usize,
    ) -> Result<RgbImage> {
        let latents = unpack_latents_2x2(tokens, lat_h as i32, lat_w as i32);
        let shift = self.vae.config().shift_factor.unwrap_or(0.0);
        let scale = self.vae.config().scaling_factor;
        let vae_scale = self.vae.config().spatial_scale_factor();
        let unscaled = latents
            .divide(&Array::from_f32(scale))
            .add(&Array::from_f32(shift));
        let px_h = (lat_h * vae_scale) as u32;
        let px_w = (lat_w * vae_scale) as u32;
        let decoded_raw = if self.should_tile_vae(px_h, px_w) {
            let (tile_px, overlap_px) = self.aligned_tile_params(vae_scale);
            self.vae
                .decode_tiled(&unscaled, tile_px / vae_scale, overlap_px / vae_scale)?
        } else {
            self.vae.decode(&unscaled)?
        };
        let decoded = decoded_raw.as_dtype(Dtype::Float32.as_i32());
        decoded.eval();

        let s = decoded.shape();
        let h = s[1] as u32;
        let w = s[2] as u32;
        let raw: Vec<u8> = decoded
            .as_slice::<f32>()
            .iter()
            .map(|&v| (((v.clamp(-1.0, 1.0) + 1.0) * 0.5) * 255.0).round() as u8)
            .collect();
        clear_cache();
        RgbImage::from_raw(w, h, raw).ok_or_else(|| {
            ImageError::InvalidInput("failed to assemble FLUX RGB image".to_string())
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn denoise_loop(
        &self,
        mut latents: Array,
        start_step: usize,
        prompt_embeds: &Array,
        pooled_prompt_embeds: &Array,
        sched: &FlowMatchEulerDiscreteScheduler,
        packed_h: usize,
        packed_w: usize,
        guidance_scale: f32,
        mut progress: Option<&mut dyn FnMut(FluxStepProgress)>,
    ) -> Result<Array> {
        let max_t = sched.config().num_train_timesteps.max(1) as f32;
        let timesteps = sched.timesteps();
        let total_steps = timesteps.len();
        let mut cache = self.teacache_threshold.map(|_| FluxStepCache::new());
        let cache_thresh = self.teacache_threshold.unwrap_or(0.0);

        for (step_idx, &t_step) in timesteps.iter().enumerate().skip(start_step) {
            let step_start = Instant::now();
            let t_norm = t_step / max_t;
            let allow_skip = step_idx > start_step && step_idx + 1 < total_steps;
            let (pred, cache_hit) = self.transformer.forward_with_cache(
                &latents,
                prompt_embeds,
                pooled_prompt_embeds,
                t_norm,
                guidance_scale,
                packed_h,
                packed_w,
                cache.as_mut(),
                cache_thresh,
                allow_skip,
            )?;
            latents = sched.step(&pred, step_idx, &latents)?;
            latents.eval();
            if let Some(cb) = progress.as_mut() {
                cb(FluxStepProgress {
                    step: step_idx + 1,
                    total_steps,
                    timestep: t_step,
                    cache_hit,
                    elapsed_secs: step_start.elapsed().as_secs_f64(),
                });
            }
        }
        Ok(latents)
    }

    /// Generate an RGB image from pre-computed text embeddings (`[1, T, joint_dim]` & `[1, pooled_dim]`).
    pub fn generate_from_embeddings(
        &self,
        prompt_embeds: &Array,
        pooled_prompt_embeds: &Array,
        opts: &FluxGenerationOptions,
    ) -> Result<RgbImage> {
        self.generate_from_embeddings_with_progress(prompt_embeds, pooled_prompt_embeds, opts, None)
    }

    /// Generate an RGB image from pre-computed text embeddings with an optional progress callback.
    pub fn generate_from_embeddings_with_progress(
        &self,
        prompt_embeds: &Array,
        pooled_prompt_embeds: &Array,
        opts: &FluxGenerationOptions,
        progress: Option<&mut dyn FnMut(FluxStepProgress)>,
    ) -> Result<RgbImage> {
        let vae_scale = self.vae.config().spatial_scale_factor() as u32;
        let step_px = vae_scale * 2;
        if opts.width == 0
            || opts.height == 0
            || opts.width % step_px != 0
            || opts.height % step_px != 0
        {
            return Err(ImageError::InvalidInput(format!(
                "FLUX dimensions ({}x{}) must be positive multiples of {step_px}",
                opts.width, opts.height
            )));
        }

        let lat_h = (opts.height / vae_scale) as usize;
        let lat_w = (opts.width / vae_scale) as usize;
        let packed_h = lat_h / 2;
        let packed_w = lat_w / 2;
        let seq_len = packed_h * packed_w;
        let ch = self.transformer.config().in_channels;

        let mut sched = self.scheduler.clone();
        let mu = sched
            .config()
            .use_dynamic_shifting
            .then(|| calculate_dynamic_shift(seq_len, sched.config()));
        sched.set_timesteps(opts.num_inference_steps, mu)?;

        let noise_vec = deterministic_gaussian_noise(seq_len * ch, opts.seed);
        let init_latents = Array::from_f32_slice(&noise_vec, &[1, seq_len as i32, ch as i32]);

        let final_tokens = self.denoise_loop(
            init_latents,
            0,
            prompt_embeds,
            pooled_prompt_embeds,
            &sched,
            packed_h,
            packed_w,
            opts.guidance_scale,
            progress,
        )?;
        self.decode_packed_latents_rgb(&final_tokens, lat_h, lat_w)
    }

    /// Image-to-image flow-matching edit starting from `init_image` at `strength in (0.0, 1.0]`.
    pub fn img2img_from_embeddings(
        &self,
        init_image: &DynamicImage,
        prompt_embeds: &Array,
        pooled_prompt_embeds: &Array,
        strength: f32,
        opts: &FluxGenerationOptions,
    ) -> Result<RgbImage> {
        self.img2img_from_embeddings_with_progress(
            init_image,
            prompt_embeds,
            pooled_prompt_embeds,
            strength,
            opts,
            None,
        )
    }

    /// Image-to-image flow-matching edit with an optional progress callback.
    pub fn img2img_from_embeddings_with_progress(
        &self,
        init_image: &DynamicImage,
        prompt_embeds: &Array,
        pooled_prompt_embeds: &Array,
        strength: f32,
        opts: &FluxGenerationOptions,
        progress: Option<&mut dyn FnMut(FluxStepProgress)>,
    ) -> Result<RgbImage> {
        if !(0.0 < strength && strength <= 1.0) {
            return Err(ImageError::InvalidInput(format!(
                "img2img strength must lie in (0, 1], got {strength}"
            )));
        }
        let vae_scale = self.vae.config().spatial_scale_factor() as u32;
        let step_px = vae_scale * 2;
        let (init_w, init_h) = init_image.dimensions();
        let target_w = if opts.width > 0 { opts.width } else { init_w };
        let target_h = if opts.height > 0 { opts.height } else { init_h };
        if target_w == 0 || target_h == 0 || target_w % step_px != 0 || target_h % step_px != 0 {
            return Err(ImageError::InvalidInput(format!(
                "FLUX img2img dimensions ({target_w}x{target_h}) must be positive multiples of {step_px}"
            )));
        }

        let resized;
        let source_img = if target_w != init_w || target_h != init_h {
            resized =
                init_image.resize_exact(target_w, target_h, image::imageops::FilterType::Lanczos3);
            &resized
        } else {
            init_image
        };
        let (w, h) = (target_w, target_h);
        let rgb = source_img.to_rgb8();
        let norm_f32: Vec<f32> = rgb
            .as_raw()
            .iter()
            .map(|&b| (f32::from(b) / 255.0) * 2.0 - 1.0)
            .collect();
        let x = Array::from_f32_slice(&norm_f32, &[1, h as i32, w as i32, 3]);
        let shift = self.vae.config().shift_factor.unwrap_or(0.0);
        let scale = self.vae.config().scaling_factor;
        let enc_raw = if self.should_tile_vae(h, w) {
            let (tile_px, overlap_px) = self.aligned_tile_params(vae_scale as usize);
            self.vae.encode_mode_tiled(&x, tile_px, overlap_px)?
        } else {
            self.vae.encode_mode(&x)?
        };
        let encoded = enc_raw
            .as_dtype(Dtype::Float32.as_i32())
            .subtract(&Array::from_f32(shift))
            .multiply(&Array::from_f32(scale));
        let clean_tokens = pack_latents_2x2(&encoded);

        let lat_h = (h / vae_scale) as usize;
        let lat_w = (w / vae_scale) as usize;
        let packed_h = lat_h / 2;
        let packed_w = lat_w / 2;
        let seq_len = packed_h * packed_w;
        let ch = self.transformer.config().in_channels;

        let mut sched = self.scheduler.clone();
        let mu = sched
            .config()
            .use_dynamic_shifting
            .then(|| calculate_dynamic_shift(seq_len, sched.config()));
        sched.set_timesteps(opts.num_inference_steps, mu)?;

        let total_steps = sched.timesteps().len();
        let run_steps = ((total_steps as f32) * strength)
            .round()
            .clamp(1.0, total_steps as f32) as usize;
        let start_step = total_steps - run_steps;

        let noise_vec = deterministic_gaussian_noise(seq_len * ch, opts.seed);
        let noise = Array::from_f32_slice(&noise_vec, &[1, seq_len as i32, ch as i32]);
        let start_latents = sched.scale_noise(&clean_tokens, start_step, &noise)?;

        let final_tokens = self.denoise_loop(
            start_latents,
            start_step,
            prompt_embeds,
            pooled_prompt_embeds,
            &sched,
            packed_h,
            packed_w,
            opts.guidance_scale,
            progress,
        )?;
        self.decode_packed_latents_rgb(&final_tokens, lat_h, lat_w)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flux_dit::FluxTransformerConfig;
    use crate::vae::AutoencoderKlConfig;

    fn tiny_flux_pipeline() -> FluxPipeline {
        let vae_cfg = AutoencoderKlConfig {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 2,
            block_out_channels: vec![4, 8],
            layers_per_block: 1,
            norm_num_groups: 4,
            scaling_factor: 0.3611,
            shift_factor: Some(0.1159),
            mid_block_add_attention: true,
            use_quant_conv: false,
            use_post_quant_conv: false,
            act_fn: "silu".to_string(),
        };
        let vae_w = crate::vae::tests::synthetic_tiny_vae_weights(&vae_cfg);
        let vae = AutoencoderKl::from_weights(vae_cfg, vae_w, Dtype::Float32).unwrap();

        let dit_cfg = FluxTransformerConfig {
            in_channels: 8,
            out_channels: Some(8),
            num_layers: 1,
            num_single_layers: 1,
            attention_head_dim: 16,
            num_attention_heads: 4,
            joint_attention_dim: 16,
            pooled_projection_dim: 8,
            guidance_embeds: true,
            patch_size: 1,
            axes_dims_rope: [4, 6, 6],
            pmetal_quantization: None,
        };
        let dit_w = crate::flux_dit::tests::synthetic_tiny_flux_weights(&dit_cfg);
        let dit =
            FluxTransformer2D::from_weights(dit_cfg, dit_w, Dtype::Float32, QuantizationMode::None)
                .unwrap();

        let sched = FlowMatchEulerDiscreteScheduler::new(FlowMatchEulerDiscreteConfig {
            use_dynamic_shifting: true,
            ..FlowMatchEulerDiscreteConfig::default()
        });
        FluxPipeline::from_parts(vae, dit, sched)
    }

    #[test]
    fn flux_t2i_and_img2img_roundtrip_shapes() {
        let pipe = tiny_flux_pipeline();
        let prompt = Array::from_f32_slice(
            &(0..48)
                .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
                .collect::<Vec<_>>(),
            &[1, 3, 16],
        );
        let pooled = Array::from_f32_slice(
            &(0..8).map(|i| (i as f32 - 3.5) * 0.06).collect::<Vec<_>>(),
            &[1, 8],
        );
        let opts = FluxGenerationOptions {
            width: 8,
            height: 8,
            num_inference_steps: 2,
            guidance_scale: 3.5,
            seed: 7,
        };
        let out = pipe
            .generate_from_embeddings(&prompt, &pooled, &opts)
            .unwrap();
        assert_eq!(out.dimensions(), (8, 8));
        let min_px = *out.as_raw().iter().min().unwrap();
        let max_px = *out.as_raw().iter().max().unwrap();
        assert!(
            max_px > min_px,
            "flux t2i generated a flat constant image ({min_px}..={max_px})"
        );

        let init = DynamicImage::ImageRgb8(out.clone());
        let edited = pipe
            .img2img_from_embeddings(&init, &prompt, &pooled, 0.5, &opts)
            .unwrap();
        assert_eq!(edited.dimensions(), (8, 8));
        assert_ne!(
            edited.as_raw(),
            out.as_raw(),
            "img2img should produce a distinct output from t2i"
        );

        let clip_cfg = crate::text_encoders::ClipTextConfig {
            vocab_size: 32,
            hidden_size: 8,
            intermediate_size: 16,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            max_position_embeddings: 8,
            layer_norm_eps: 1e-5,
            hidden_act: "quick_gelu".to_string(),
            eos_token_id: 31,
            pad_token_id: 31,
        };
        let t5_cfg = crate::text_encoders::T5Config {
            model_type: Some("t5".to_string()),
            vocab_size: 32,
            d_model: 16,
            d_kv: 4,
            d_ff: 24,
            num_layers: 1,
            num_heads: 4,
            relative_attention_num_buckets: 8,
            relative_attention_max_distance: 16,
            layer_norm_epsilon: 1e-6,
            dense_act_fn: "gelu_new".to_string(),
            feed_forward_proj: Some("gated-gelu".to_string()),
            is_gated_act: true,
            pad_token_id: 0,
            eos_token_id: 1,
        };
        let clip = crate::text_encoders::tests::synthetic_tiny_clip(&clip_cfg);
        let t5 = crate::text_encoders::tests::synthetic_tiny_t5(&t5_cfg);
        let (_, pooled_enc) = clip
            .forward_ids(&Array::from_slice(&[2i32, 4, 31], &[1, 3]))
            .unwrap();
        let t5_enc = t5
            .forward_ids(&Array::from_slice(&[5i32, 8, 1], &[1, 3]), None)
            .unwrap();
        let mut with_enc = tiny_flux_pipeline().with_text_encoders(clip, t5);
        assert!(with_enc.has_text_encoders());
        let enc_img = with_enc
            .generate_from_embeddings(&t5_enc, &pooled_enc, &opts)
            .unwrap();
        assert_eq!(enc_img.dimensions(), (8, 8));
        with_enc.unload_text_encoders();
        assert!(!with_enc.has_text_encoders());
    }

    #[test]
    fn flux_progress_callback_teacache_and_auto_vae_tiling() {
        let prompt = Array::from_f32_slice(
            &(0..48)
                .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
                .collect::<Vec<_>>(),
            &[1, 3, 16],
        );
        let pooled = Array::from_f32_slice(
            &(0..8).map(|i| (i as f32 - 3.5) * 0.06).collect::<Vec<_>>(),
            &[1, 8],
        );
        let opts = FluxGenerationOptions {
            width: 16,
            height: 16,
            num_inference_steps: 4,
            guidance_scale: 3.5,
            seed: 19,
        };

        // High TeaCache threshold should produce at least one cache hit on interior steps
        // while keeping first and last steps as misses.
        let pipe = tiny_flux_pipeline()
            .with_teacache(Some(10.0))
            .with_vae_tiling(8, 8, 4);
        let mut steps = Vec::new();
        let mut cb = |p: FluxStepProgress| steps.push(p);
        let out = pipe
            .generate_from_embeddings_with_progress(&prompt, &pooled, &opts, Some(&mut cb))
            .unwrap();
        assert_eq!(out.dimensions(), (16, 16));
        assert_eq!(steps.len(), 4);
        assert!(!steps[0].cache_hit, "first step must not skip");
        assert!(!steps[3].cache_hit, "last step must not skip");
        assert!(
            steps[1..3].iter().any(|s| s.cache_hit),
            "interior steps should hit TeaCache with high threshold"
        );
        assert!(
            steps
                .iter()
                .enumerate()
                .all(|(i, s)| s.step == i + 1 && s.total_steps == 4)
        );
    }
}
