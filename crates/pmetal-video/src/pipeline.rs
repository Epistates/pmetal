//! End-to-end Wan2.1 / Wan2.2 text-to-video and image-to-video pipeline.
//!
//! Coordinates [`Umt5Encoder`], [`WanTransformer3D`] (single dense or dual MoE
//! experts via `boundary_ratio`), [`WanScheduler`] (`UniPC` / `FlowMatchEuler`),
//! [`AutoencoderKLWan`] (Wan2.2 48-ch and Wan2.1 16-ch VAEs), and streaming
//! MP4/GIF export via [`pmetal_image::VideoPipeEncoder`].

use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::time::Instant;

use image::codecs::gif::{GifEncoder, Repeat};
use image::{Delay, Frame, ImageBuffer, Rgba, imageops::FilterType};
use pmetal_image::{VideoPipeEncoder, VideoUpscaleOptions, is_gif_path};
use pmetal_runtime::compat::{Array, Dtype, ops};
use pmetal_runtime::inline_array::clear_cache;

use crate::config::{
    WanModelIndex, WanPipelineConfig, WanRequest, WanTransformerConfig, WanVaeConfig, WanVariant,
    detect_wan_variant, read_json,
};
use crate::error::{Result, VideoError};
use crate::scheduler::WanScheduler;
use crate::transformer::WanTransformer3D;
use crate::umt5::Umt5Encoder;
use crate::vae::AutoencoderKLWan;

/// High-level pipeline stages reported via [`VideoEvent`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoStage {
    /// Encoding positive and negative text prompts with UMT5-XXL.
    EncodingText,
    /// Encoding conditioning image(s) through the causal 3D VAE.
    EncodingCondition,
    /// Running the main / high-noise diffusion transformer stage.
    DenoisingHighNoise,
    /// Running the low-noise expert (`transformer_2`) below `boundary_ratio`.
    DenoisingLowNoise,
    /// Decoding latent video chunks through the causal 3D VAE.
    DecodingVideo,
    /// Writing MP4/GIF container frames.
    WritingOutput,
}

/// Progress event emitted during [`WanVideoPipeline::generate`].
#[derive(Debug, Clone)]
pub enum VideoEvent {
    /// Transitioned to a new pipeline stage.
    Stage(VideoStage),
    /// Completed one diffusion denoising step.
    Step {
        /// 1-based completed step index.
        step: usize,
        /// Total denoising steps.
        total_steps: usize,
        /// Current diffusion timestep (`0..=1000`).
        timestep: f32,
        /// Active expert index (`1` or `2`).
        expert: u8,
    },
}

/// Summary report returned after generating a video clip.
#[derive(Debug, Clone)]
pub struct VideoReport {
    /// Destination output file path.
    pub output_path: PathBuf,
    /// Detected model variant (`wan2.2-ti2v-5b`, `wan2.2-t2v-a14b`, etc.).
    pub variant: WanVariant,
    /// Output frame width in pixels.
    pub width: u32,
    /// Output frame height in pixels.
    pub height: u32,
    /// Actual output video frame count (`1 + 4 * k`).
    pub num_frames: usize,
    /// Output frame rate.
    pub fps: f32,
    /// Seed used for noise generation.
    pub seed: u64,
    /// Total end-to-end generation time in seconds.
    pub elapsed_secs: f64,
}

pub(crate) use pmetal_image::deterministic_gaussian_noise;

pub(crate) fn load_image_ndhwc_frame(path: &Path, width: u32, height: u32) -> Result<Array> {
    let img = image::open(path)?.resize_exact(width, height, FilterType::Lanczos3);
    let rgb = img.to_rgb8();
    let mut data = Vec::with_capacity((width * height * 3) as usize);
    for px in rgb.pixels() {
        for &c in &px.0 {
            data.push((f32::from(c) / 127.5) - 1.0);
        }
    }
    Ok(Array::from_slice(
        &data,
        &[1, 1, height as i32, width as i32, 3],
    ))
}

pub(crate) fn write_frames(
    output: &Path,
    decoded_ndhwc: &Array,
    fps: f32,
    codec: &str,
    crf: u8,
) -> Result<(usize, u32, u32)> {
    let f32_frames = if decoded_ndhwc.dtype() == Dtype::Float32 {
        decoded_ndhwc.clone()
    } else {
        decoded_ndhwc.as_dtype(Dtype::Float32.as_i32())
    };
    f32_frames.eval();
    let s = f32_frames.shape();
    let (num_frames, height, width, channels) =
        (s[1] as usize, s[2] as u32, s[3] as u32, s[4] as usize);
    if channels != 3 {
        return Err(VideoError::InvalidInput(format!(
            "expected 3 RGB channels from VAE decode, got {channels}"
        )));
    }
    let raw = f32_frames.as_slice::<f32>();
    let frame_stride = (height as usize) * (width as usize) * 3;

    if let Some(parent) = output.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    if is_gif_path(output) {
        let out_file = File::create(output)?;
        let mut enc = GifEncoder::new_with_speed(BufWriter::new(out_file), 10);
        enc.set_repeat(Repeat::Infinite)?;
        let ms = (1000.0 / f64::from(fps.max(1.0)))
            .round()
            .clamp(10.0, 60_000.0) as u32;
        let delay = Delay::from_numer_denom_ms(ms, 1);

        for f in 0..num_frames {
            let slice = &raw[f * frame_stride..(f + 1) * frame_stride];
            let mut rgba_buf = Vec::with_capacity((width as usize) * (height as usize) * 4);
            for px in slice.as_chunks::<3>().0 {
                rgba_buf.push(((px[0] + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8);
                rgba_buf.push(((px[1] + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8);
                rgba_buf.push(((px[2] + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8);
                rgba_buf.push(255);
            }
            let img: ImageBuffer<Rgba<u8>, _> = ImageBuffer::from_raw(width, height, rgba_buf)
                .ok_or_else(|| {
                    VideoError::InvalidInput("frame buffer size mismatch during GIF encode".into())
                })?;
            enc.encode_frame(Frame::from_parts(img, 0, 0, delay))?;
        }
    } else {
        let pipe_opts = VideoUpscaleOptions {
            video_codec: codec.to_string(),
            video_crf: crf,
            fps: Some(fps),
            ..Default::default()
        };
        let mut enc = VideoPipeEncoder::spawn(
            output,
            width,
            height,
            &format!("{fps:.4}"),
            None,
            &pipe_opts,
        )?;
        let mut rgb_buf = vec![0u8; frame_stride];
        for f in 0..num_frames {
            let slice = &raw[f * frame_stride..(f + 1) * frame_stride];
            for (dst, &src) in rgb_buf.iter_mut().zip(slice.iter()) {
                *dst = ((src + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
            }
            enc.write_rgb_frame(&rgb_buf)?;
        }
        enc.finish()?;
    }

    Ok((num_frames, width, height))
}

fn effective_cfg_enabled(guidance_scale: f32, guidance_scale_2: Option<f32>) -> bool {
    guidance_scale > 1.0 || guidance_scale_2.is_some_and(|g| g > 1.0)
}

fn expert_guidance_scale(
    target_expert: u8,
    guidance_scale: f32,
    guidance_scale_2: Option<f32>,
) -> Option<f32> {
    let scale = if target_expert == 2 {
        guidance_scale_2.unwrap_or(guidance_scale)
    } else {
        guidance_scale
    };
    (scale > 1.0).then_some(scale)
}

/// Unified Apple Silicon Wan2.1 / Wan2.2 video generation pipeline.
pub struct WanVideoPipeline {
    bundle_dir: PathBuf,
    config: WanPipelineConfig,
    model_index: WanModelIndex,
    transformer_cfg: WanTransformerConfig,
    vae_cfg: WanVaeConfig,
    variant: WanVariant,
    scheduler_json: Option<serde_json::Value>,
    vae_dtype: Dtype,
    batch_cfg: bool,
    umt5: Option<Umt5Encoder>,
    transformer: Option<WanTransformer3D>,
    transformer_2: Option<WanTransformer3D>,
    vae: Option<AutoencoderKLWan>,
}

impl WanVideoPipeline {
    /// Inspect and prepare a Diffusers Wan bundle directory.
    ///
    /// When `config.staged == true` (default), weights are loaded on demand per
    /// stage (`UMT5` -> `Transformer` -> `Transformer 2` -> `VAE`) so 5B/14B/MoE
    /// pipelines stay inside tight Apple Silicon unified memory limits.
    pub fn from_dir(dir: impl AsRef<Path>, config: WanPipelineConfig) -> Result<Self> {
        let bundle_dir = dir.as_ref().to_path_buf();
        let model_index: WanModelIndex = read_json(&bundle_dir.join("model_index.json"))?;
        let transformer_cfg: WanTransformerConfig =
            read_json(&bundle_dir.join("transformer/config.json"))?;
        let vae_cfg: WanVaeConfig = read_json(&bundle_dir.join("vae/config.json"))?;
        vae_cfg.validate()?;

        let scheduler_path = bundle_dir.join("scheduler/scheduler_config.json");
        let scheduler_json = if scheduler_path.is_file() {
            Some(read_json::<serde_json::Value>(&scheduler_path)?)
        } else {
            None
        };

        let variant = detect_wan_variant(&model_index, &transformer_cfg, &vae_cfg);

        let mut pipe = Self {
            bundle_dir,
            config,
            model_index,
            transformer_cfg,
            vae_cfg,
            variant,
            scheduler_json,
            vae_dtype: Dtype::Float32,
            batch_cfg: false,
            umt5: None,
            transformer: None,
            transformer_2: None,
            vae: None,
        };
        if !pipe.config.staged {
            pipe.preload_all()?;
        }
        Ok(pipe)
    }

    /// Configure the compute dtype (`Dtype::Float32` or `Dtype::Bfloat16`) for `AutoencoderKLWan`.
    pub fn with_vae_dtype(mut self, dtype: Dtype) -> Result<Self> {
        if !matches!(dtype, Dtype::Float32 | Dtype::Bfloat16) {
            return Err(VideoError::InvalidConfig(format!(
                "AutoencoderKLWan only supports Float32 or Bfloat16, got {dtype:?}"
            )));
        }
        self.vae_dtype = dtype;
        Ok(self)
    }

    /// Enable or disable optional batch-2 classifier-free guidance (`[cond, uncond]`).
    ///
    /// Automatically falls back to sequential CFG when the conditional and
    /// unconditional prompt lengths differ or memory headroom is tight.
    pub fn with_batch_cfg(mut self, enabled: bool) -> Self {
        self.batch_cfg = enabled;
        self
    }

    /// Detected Wan architecture variant.
    pub fn variant(&self) -> WanVariant {
        self.variant
    }

    /// Bundle root directory.
    pub fn bundle_dir(&self) -> &Path {
        &self.bundle_dir
    }

    fn load_umt5(&self) -> Result<Umt5Encoder> {
        let tok_path = self.bundle_dir.join("tokenizer/tokenizer.json");
        Umt5Encoder::from_dir(
            &self.bundle_dir.join("text_encoder"),
            tok_path.is_file().then_some(tok_path.as_path()),
            self.config.precision.to_quant_mode(),
        )
    }

    fn load_transformer(&self, dir_name: &str) -> Result<WanTransformer3D> {
        WanTransformer3D::from_dir(
            &self.bundle_dir.join(dir_name),
            self.config.precision.to_quant_mode(),
        )
    }

    fn load_vae(&self) -> Result<AutoencoderKLWan> {
        AutoencoderKLWan::from_dir_with_dtype(&self.bundle_dir.join("vae"), self.vae_dtype)
    }

    fn preload_all(&mut self) -> Result<()> {
        if self.umt5.is_none() {
            self.umt5 = Some(self.load_umt5()?);
        }
        if self.transformer.is_none() {
            self.transformer = Some(self.load_transformer("transformer")?);
        }
        if self.model_index.has_second_expert() && self.transformer_2.is_none() {
            self.transformer_2 = Some(self.load_transformer("transformer_2")?);
        }
        if self.vae.is_none() {
            self.vae = Some(self.load_vae()?);
        }
        Ok(())
    }

    /// Generate a video clip from `request` and write it to `request.output_path`.
    pub fn generate(
        &mut self,
        request: &WanRequest,
        mut on_event: Option<&mut dyn FnMut(VideoEvent)>,
    ) -> Result<VideoReport> {
        let start = Instant::now();
        if request.prompt.trim().is_empty() {
            return Err(VideoError::InvalidInput("prompt cannot be empty".into()));
        }
        if request.num_frames == 0 || request.num_inference_steps == 0 {
            return Err(VideoError::InvalidInput(
                "num_frames and num_inference_steps must be >= 1".into(),
            ));
        }

        let stride = self.vae_cfg.latent_spatial_stride();
        let [patch_t, patch_h, patch_w] = self.transformer_cfg.patch_size;
        if [patch_t, patch_h, patch_w].contains(&0) {
            return Err(VideoError::InvalidConfig(
                "Wan patch dimensions must be positive".into(),
            ));
        }
        let temporal_stride = self.vae_cfg.latent_temporal_stride();
        let num_lat_frames = 1 + (request.num_frames - 1) / temporal_stride;
        let actual_frames = 1 + (num_lat_frames - 1) * temporal_stride;
        let lat_h = (request.height as usize) / self.vae_cfg.latent_spatial_stride();
        let lat_w = (request.width as usize) / self.vae_cfg.latent_spatial_stride();
        let z_dim = self.vae_cfg.z_dim;

        if request.width == 0
            || request.height == 0
            || !(request.width as usize).is_multiple_of(stride)
            || !(request.height as usize).is_multiple_of(stride)
            || !lat_h.is_multiple_of(patch_h)
            || !lat_w.is_multiple_of(patch_w)
            || !num_lat_frames.is_multiple_of(patch_t)
            || (self.model_index.expand_timesteps && patch_t != 1)
        {
            return Err(VideoError::InvalidInput(
                "Wan dimensions must align with the VAE and transformer patch grid".into(),
            ));
        }
        let checked_size = |dims: &[usize]| {
            dims.iter()
                .try_fold(1usize, |n, &d| n.checked_mul(d))
                .filter(|&n| n > 0 && i32::try_from(n).is_ok())
                .ok_or_else(|| {
                    VideoError::InvalidInput("Wan tensor exceeds runtime dimensions".into())
                })
        };
        let seq_len_tokens =
            checked_size(&[num_lat_frames / patch_t, lat_h / patch_h, lat_w / patch_w])?;
        let total_elems = checked_size(&[num_lat_frames, lat_h, lat_w, z_dim])?;
        let mut scheduler = WanScheduler::for_sequence(
            self.config.scheduler,
            self.config.flow_shift,
            self.scheduler_json.as_ref(),
            request.num_inference_steps,
            seq_len_tokens,
        )?;

        // 1. Text encoding via UMT5-XXL.
        if let Some(cb) = on_event.as_deref_mut() {
            cb(VideoEvent::Stage(VideoStage::EncodingText));
        }
        let max_seq = request.max_sequence_length.clamp(1, 512);
        let do_cfg = effective_cfg_enabled(request.guidance_scale, request.guidance_scale_2);
        let (pos_embeds, neg_embeds) = {
            if self.umt5.is_none() {
                self.umt5 = Some(self.load_umt5()?);
            }
            let t5 = self.umt5.as_ref().expect("just loaded");
            let pos = t5.encode_prompt(&request.prompt, max_seq)?;
            let neg = if do_cfg {
                Some(t5.encode_prompt(&request.negative_prompt, max_seq)?)
            } else {
                None
            };
            (pos, neg)
        };
        if self.config.staged {
            self.umt5 = None;
            clear_cache();
        }

        // 2. Optional I2V image conditioning via causal 3D VAE encoder.
        let i2v_cond = if let Some(ref img_path) = request.image_path {
            if let Some(cb) = on_event.as_deref_mut() {
                cb(VideoEvent::Stage(VideoStage::EncodingCondition));
            }
            if self.vae.is_none() {
                self.vae = Some(self.load_vae()?);
            }
            let vae = self.vae.as_ref().expect("just loaded");
            let first = load_image_ndhwc_frame(img_path, request.width, request.height)?;
            let cond = if self.model_index.expand_timesteps {
                let z = vae.normalize_latents(&vae.encode_mode(&first)?);
                z.eval();
                Some(z)
            } else {
                let mut frames = vec![first];
                if actual_frames > 2 {
                    let mid = Array::zeros(
                        &[
                            1,
                            (actual_frames - 2) as i32,
                            request.height as i32,
                            request.width as i32,
                            3,
                        ],
                        Dtype::Float32.as_i32(),
                    );
                    frames.push(mid);
                }
                if actual_frames > 1 {
                    let tail = if let Some(ref last_p) = request.last_image_path {
                        load_image_ndhwc_frame(last_p, request.width, request.height)?
                    } else {
                        Array::zeros(
                            &[1, 1, request.height as i32, request.width as i32, 3],
                            Dtype::Float32.as_i32(),
                        )
                    };
                    frames.push(tail);
                }
                let video_cond = ops::concatenate_owned_axis(&frames, 1);
                let lat_cond = vae.normalize_latents(&vae.encode_mode(&video_cond)?);

                // Build [1, num_lat_frames, lat_h, lat_w, temporal_stride] binary frame mask.
                let mut mask_vals = vec![0.0f32; actual_frames * lat_h * lat_w];
                let hw = lat_h * lat_w;
                mask_vals[..hw].fill(1.0);
                if request.last_image_path.is_some() && actual_frames > 1 {
                    mask_vals[(actual_frames - 1) * hw..].fill(1.0);
                }
                let raw_mask = Array::from_slice(
                    &mask_vals,
                    &[1, actual_frames as i32, lat_h as i32, lat_w as i32, 1],
                );
                let m0 = raw_mask
                    .slice(&[0, 0, 0, 0, 0], &[1, 1, lat_h as i32, lat_w as i32, 1])
                    .broadcast_to(&[1, temporal_stride as i32, lat_h as i32, lat_w as i32, 1]);
                let packed_mask = if actual_frames > 1 {
                    let rest = raw_mask.slice(
                        &[0, 1, 0, 0, 0],
                        &[1, actual_frames as i32, lat_h as i32, lat_w as i32, 1],
                    );
                    ops::concatenate_owned_axis(&[m0, rest], 1)
                } else {
                    m0
                }
                .reshape(&[
                    1,
                    num_lat_frames as i32,
                    temporal_stride as i32,
                    lat_h as i32,
                    lat_w as i32,
                ])
                .transpose_axes(&[0, 1, 3, 4, 2]);
                let full_cond = ops::concatenate_owned_axis(&[packed_mask, lat_cond], -1);
                full_cond.eval();
                Some(full_cond)
            };
            if self.config.staged {
                self.vae = None;
                clear_cache();
            }
            cond
        } else {
            if self.transformer_cfg.in_channels > z_dim {
                return Err(VideoError::InvalidInput(format!(
                    "model requires {} input channels (image-to-video), please pass `--image`",
                    self.transformer_cfg.in_channels
                )));
            }
            None
        };

        // 3. Prepare initial Gaussian latents & scheduler.
        let noise_vec = deterministic_gaussian_noise(total_elems, request.seed);
        let mut latents = Array::from_slice(
            &noise_vec,
            &[
                1,
                num_lat_frames as i32,
                lat_h as i32,
                lat_w as i32,
                z_dim as i32,
            ],
        );
        let timesteps = scheduler.timesteps();

        let boundary_timestep = self
            .model_index
            .boundary_ratio
            .filter(|_| self.model_index.has_second_expert())
            .map(|r| r * 1000.0);

        let first_frame_mask_expand = if self.model_index.expand_timesteps && i2v_cond.is_some() {
            let mut m = vec![1.0f32; num_lat_frames * lat_h * lat_w];
            m[..(lat_h * lat_w)].fill(0.0);
            Some(Array::from_slice(
                &m,
                &[1, num_lat_frames as i32, lat_h as i32, lat_w as i32, 1],
            ))
        } else {
            None
        };

        let mut active_expert: u8 = 0;
        for (step_idx, &t) in timesteps.iter().enumerate() {
            let use_second = boundary_timestep.is_some_and(|b| t < b);
            let target_expert = if use_second { 2 } else { 1 };

            if target_expert != active_expert {
                if let Some(cb) = on_event.as_deref_mut() {
                    cb(VideoEvent::Stage(if target_expert == 2 {
                        VideoStage::DenoisingLowNoise
                    } else {
                        VideoStage::DenoisingHighNoise
                    }));
                }
                if target_expert == 1 && self.transformer.is_none() {
                    self.transformer = Some(self.load_transformer("transformer")?);
                } else if target_expert == 2 {
                    if self.config.staged {
                        self.transformer = None;
                        clear_cache();
                    }
                    if self.transformer_2.is_none() {
                        self.transformer_2 = Some(self.load_transformer("transformer_2")?);
                    }
                }
                active_expert = target_expert;
            }

            let dit = if target_expert == 2 {
                self.transformer_2.as_ref().expect("loaded expert 2")
            } else {
                self.transformer.as_ref().expect("loaded expert 1")
            };

            let latent_input =
                if let (Some(cond), Some(mask)) = (&i2v_cond, &first_frame_mask_expand) {
                    let ones = Array::from_f32(1.0);
                    ones.subtract(mask)
                        .multiply(cond)
                        .add(&mask.multiply(&latents))
                } else if let Some(cond) = &i2v_cond {
                    ops::concatenate_owned_axis(&[latents.clone(), cond.clone()], -1)
                } else {
                    latents.clone()
                };

            let ts_arr = if self.model_index.expand_timesteps {
                if let Some(ref mask) = first_frame_mask_expand {
                    // [1, F_lat, H_lat/2, W_lat/2, 1] * t -> [1, seq_len]
                    let hp = (lat_h / patch_h) as i32;
                    let wp = (lat_w / patch_w) as i32;
                    let sub = mask
                        .reshape(&[
                            1,
                            num_lat_frames as i32,
                            hp,
                            patch_h as i32,
                            wp,
                            patch_w as i32,
                            1,
                        ])
                        .slice(
                            &[0, 0, 0, 0, 0, 0, 0],
                            &[1, num_lat_frames as i32, hp, 1, wp, 1, 1],
                        )
                        .reshape(&[1, seq_len_tokens as i32]);
                    sub.multiply(&Array::from_f32(t))
                } else {
                    Array::from_slice(&vec![t; seq_len_tokens], &[1, seq_len_tokens as i32])
                }
            } else {
                Array::from_slice(&[t], &[1])
            };

            let cfg_scale = if do_cfg && neg_embeds.is_some() {
                expert_guidance_scale(
                    target_expert,
                    request.guidance_scale,
                    request.guidance_scale_2,
                )
            } else {
                None
            };
            let pred = if let (Some(neg), Some(scale)) = (neg_embeds.as_ref(), cfg_scale) {
                let can_batch = self.batch_cfg
                    && pos_embeds.shape() == neg.shape()
                    && (total_elems.saturating_mul(2)) <= 64 * 1024 * 1024;
                if can_batch {
                    let b_in =
                        ops::concatenate_owned_axis(&[latent_input.clone(), latent_input], 0);
                    let b_ts = ops::concatenate_owned_axis(&[ts_arr.clone(), ts_arr], 0);
                    let b_txt = ops::concatenate_owned_axis(&[pos_embeds.clone(), neg.clone()], 0);
                    let both = dit.forward_ndhwc(&b_in, &b_ts, &b_txt)?;
                    let parts = ops::split(&both, 2, 0);
                    let cond = &parts[0];
                    let uncond = &parts[1];
                    uncond.add(&cond.subtract(uncond).multiply(&Array::from_f32(scale)))
                } else {
                    let cond = dit.forward_ndhwc(&latent_input, &ts_arr, &pos_embeds)?;
                    let uncond = dit.forward_ndhwc(&latent_input, &ts_arr, neg)?;
                    uncond.add(&cond.subtract(&uncond).multiply(&Array::from_f32(scale)))
                }
            } else {
                dit.forward_ndhwc(&latent_input, &ts_arr, &pos_embeds)?
            };
            pred.eval();

            latents = scheduler.step(&pred, &latents)?;
            latents.eval();

            if let Some(cb) = on_event.as_deref_mut() {
                cb(VideoEvent::Step {
                    step: step_idx + 1,
                    total_steps: timesteps.len(),
                    timestep: t,
                    expert: target_expert,
                });
            }
        }

        if let (Some(cond), Some(mask)) = (&i2v_cond, &first_frame_mask_expand) {
            let ones = Array::from_f32(1.0);
            latents = ones
                .subtract(mask)
                .multiply(cond)
                .add(&mask.multiply(&latents));
        }

        if self.config.staged {
            self.transformer = None;
            self.transformer_2 = None;
            clear_cache();
        }

        // 4. VAE decode + MP4/GIF write.
        if let Some(cb) = on_event.as_deref_mut() {
            cb(VideoEvent::Stage(VideoStage::DecodingVideo));
        }
        if self.vae.is_none() {
            self.vae = Some(self.load_vae()?);
        }
        let decoded = {
            let vae = self.vae.as_ref().expect("just loaded");
            let denorm = vae.denormalize_latents(&latents);
            vae.decode(&denorm, self.config.vae_tiling)?
        };
        if self.config.staged {
            self.vae = None;
            clear_cache();
        }

        if let Some(cb) = on_event {
            cb(VideoEvent::Stage(VideoStage::WritingOutput));
        }
        let (out_frames, out_w, out_h) = write_frames(
            &request.output_path,
            &decoded,
            request.fps,
            &request.video_codec,
            request.video_crf,
        )?;

        Ok(VideoReport {
            output_path: request.output_path.clone(),
            variant: self.variant,
            width: out_w,
            height: out_h,
            num_frames: out_frames,
            fps: request.fps,
            seed: request.seed,
            elapsed_secs: start.elapsed().as_secs_f64(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cfg_enables_when_only_guidance_scale_2_exceeds_one() {
        assert!(!effective_cfg_enabled(1.0, None));
        assert!(!effective_cfg_enabled(1.0, Some(1.0)));
        assert!(effective_cfg_enabled(1.0, Some(4.0)));
        assert!(effective_cfg_enabled(3.5, Some(1.0)));
        assert_eq!(expert_guidance_scale(1, 1.0, Some(4.0)), None);
        assert_eq!(expert_guidance_scale(2, 1.0, Some(4.0)), Some(4.0));
        assert_eq!(expert_guidance_scale(1, 3.5, Some(1.0)), Some(3.5));
        assert_eq!(expert_guidance_scale(2, 3.5, Some(1.0)), None);
        assert_eq!(expert_guidance_scale(2, 3.5, None), Some(3.5));
    }
}
