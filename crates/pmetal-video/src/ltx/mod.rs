//! End-to-end Lightricks LTX-Video T2V & I2V pipeline (`LtxVideoPipeline`).

pub mod config;
pub mod model;

pub use config::{LtxTransformerConfig, LtxVaeConfig, is_ltx_video_dir};
pub use model::{LtxTransformer3D, LtxVae3D};

use std::path::{Path, PathBuf};
use std::time::Instant;

use pmetal_image::{
    FlowMatchEulerDiscreteConfig, FlowMatchEulerDiscreteScheduler, T5EncoderModel,
    deterministic_gaussian_noise,
};
use pmetal_runtime::compat::{Array, Dtype, ops};
use pmetal_runtime::inline_array::clear_cache;

use crate::config::{WanPipelineConfig, WanRequest, WanVariant};
use crate::error::Result;
use crate::pipeline::{VideoEvent, VideoReport, VideoStage, load_image_ndhwc_frame, write_frames};

/// Native Apple Silicon Lightricks LTX-Video pipeline (T2V & I2V).
///
/// Uses the full causal 3D encoder stack ([`LtxVae3D::encode_mode`]) for I2V
/// first-frame conditioning when present, and reads `vae/config.json` metadata
/// in `staged` mode without loading VAE weights alongside the transformer.
pub struct LtxVideoPipeline {
    bundle_dir: PathBuf,
    config: WanPipelineConfig,
    scheduler_config: FlowMatchEulerDiscreteConfig,
    transformer_config: Option<LtxTransformerConfig>,
    vae_config: Option<LtxVaeConfig>,
    text_encoder: Option<T5EncoderModel>,
    transformer: Option<LtxTransformer3D>,
    vae: Option<LtxVae3D>,
}

fn load_ltx_scheduler_config(bundle_dir: &Path) -> Result<FlowMatchEulerDiscreteConfig> {
    let path = bundle_dir.join("scheduler").join("scheduler_config.json");
    if path.is_file() {
        crate::config::read_json::<FlowMatchEulerDiscreteConfig>(&path)
    } else {
        Ok(FlowMatchEulerDiscreteConfig::default())
    }
}

fn clamp_first_frame(
    latents: &Array,
    cond_first: &Array,
    lat_f: usize,
    frame_tokens: usize,
    seq_len: usize,
) -> Array {
    if lat_f > 1 {
        let rest = ops::slice_axis(latents, 1, frame_tokens as i32, seq_len as i32);
        ops::concatenate_axis(&[cond_first, &rest], 1)
    } else {
        cond_first.clone()
    }
}

impl LtxVideoPipeline {
    /// Prepare an LTX-Video Diffusers bundle directory (`text_encoder/`, `transformer/`, `vae/`).
    pub fn from_dir(dir: impl AsRef<Path>, config: WanPipelineConfig) -> Result<Self> {
        let bundle_dir = dir.as_ref().to_path_buf();
        let scheduler_config = load_ltx_scheduler_config(&bundle_dir)?;
        let tx_cfg_path = bundle_dir.join("transformer").join("config.json");
        let transformer_config = if tx_cfg_path.is_file() {
            Some(crate::config::read_json::<LtxTransformerConfig>(
                &tx_cfg_path,
            )?)
        } else {
            None
        };
        let vae_cfg_path = bundle_dir.join("vae").join("config.json");
        let vae_config = if vae_cfg_path.is_file() {
            Some(crate::config::read_json::<LtxVaeConfig>(&vae_cfg_path)?)
        } else {
            None
        };
        if !config.staged {
            let te_dir = bundle_dir.join("text_encoder");
            let tok = bundle_dir.join("tokenizer").join("tokenizer.json");
            let text_encoder = Some(T5EncoderModel::from_dir(
                &te_dir,
                tok.is_file().then_some(tok.as_path()),
                256,
                config.precision.to_quant_mode(),
            )?);
            let transformer = Some(LtxTransformer3D::from_dir(
                &bundle_dir.join("transformer"),
                Dtype::Bfloat16,
                config.precision.to_quant_mode(),
            )?);
            let vae = Some(LtxVae3D::from_dir(
                &bundle_dir.join("vae"),
                Dtype::Bfloat16,
            )?);
            return Ok(Self {
                bundle_dir,
                config,
                scheduler_config,
                transformer_config,
                vae_config,
                text_encoder,
                transformer,
                vae,
            });
        }
        Ok(Self {
            bundle_dir,
            config,
            scheduler_config,
            transformer_config,
            vae_config,
            text_encoder: None,
            transformer: None,
            vae: None,
        })
    }

    /// Construct from pre-built components (useful in unit tests).
    pub fn from_parts(
        text_encoder: T5EncoderModel,
        transformer: LtxTransformer3D,
        vae: LtxVae3D,
    ) -> Self {
        let transformer_config = Some(transformer.config().clone());
        let vae_config = Some(vae.config().clone());
        Self {
            bundle_dir: PathBuf::new(),
            config: WanPipelineConfig {
                staged: false,
                ..WanPipelineConfig::default()
            },
            scheduler_config: FlowMatchEulerDiscreteConfig::default(),
            transformer_config,
            vae_config,
            text_encoder: Some(text_encoder),
            transformer: Some(transformer),
            vae: Some(vae),
        }
    }

    fn load_text_encoder(&self) -> Result<T5EncoderModel> {
        let te_dir = self.bundle_dir.join("text_encoder");
        let tok = self.bundle_dir.join("tokenizer").join("tokenizer.json");
        Ok(T5EncoderModel::from_dir(
            &te_dir,
            tok.is_file().then_some(tok.as_path()),
            256,
            self.config.precision.to_quant_mode(),
        )?)
    }

    fn load_transformer(&self) -> Result<LtxTransformer3D> {
        LtxTransformer3D::from_dir(
            &self.bundle_dir.join("transformer"),
            Dtype::Bfloat16,
            self.config.precision.to_quant_mode(),
        )
    }

    fn load_vae(&self) -> Result<LtxVae3D> {
        LtxVae3D::from_dir(&self.bundle_dir.join("vae"), Dtype::Bfloat16)
    }

    /// Run text-to-video or image-to-video generation writing MP4/GIF to `request.output_path`.
    pub fn generate(
        &mut self,
        request: &WanRequest,
        mut on_event: Option<&mut dyn FnMut(VideoEvent)>,
    ) -> Result<VideoReport> {
        let start = Instant::now();
        if let Some(cb) = on_event.as_deref_mut() {
            cb(VideoEvent::Stage(VideoStage::EncodingText));
        }

        if self.text_encoder.is_none() {
            self.text_encoder = Some(self.load_text_encoder()?);
        }
        let (pos_emb, neg_emb) = {
            let te = self.text_encoder.as_ref().expect("just loaded");
            let (p, _) = te.encode_prompt(&request.prompt)?;
            let n = if request.guidance_scale > 1.0 {
                let (ne, _) = te.encode_prompt(&request.negative_prompt)?;
                Some(ne)
            } else {
                None
            };
            p.eval();
            if let Some(ref ne) = n {
                ne.eval();
            }
            (p, n)
        };
        if self.config.staged {
            self.text_encoder = None;
            clear_cache();
        }

        self.generate_from_embeddings(request, &pos_emb, neg_emb.as_ref(), on_event, start)
    }

    /// Denoise & decode directly from precomputed T5 text embeddings (exposed for tests and callers).
    pub fn generate_from_embeddings(
        &mut self,
        request: &WanRequest,
        pos_emb: &Array,
        neg_emb: Option<&Array>,
        mut on_event: Option<&mut dyn FnMut(VideoEvent)>,
        start: Instant,
    ) -> Result<VideoReport> {
        // Derive compression ratios from `vae/config.json` metadata without loading
        // VAE weights alongside the transformer in `staged` mode.
        let (spatial_ratio, temp_ratio) = if let Some(ref cfg) = self.vae_config {
            (
                cfg.spatial_scale_factor() as u32,
                cfg.temporal_scale_factor(),
            )
        } else if let Some(ref vae) = self.vae {
            (
                vae.config().spatial_scale_factor() as u32,
                vae.config().temporal_scale_factor(),
            )
        } else {
            (32u32, 8usize)
        };

        let lat_h = (request.height / spatial_ratio).max(1) as usize;
        let lat_w = (request.width / spatial_ratio).max(1) as usize;
        let lat_f = ((request.num_frames.saturating_sub(1)) / temp_ratio + 1).max(1);
        let c_lat = self
            .transformer
            .as_ref()
            .map(|d| d.config().in_channels)
            .or_else(|| self.transformer_config.as_ref().map(|c| c.in_channels))
            .or_else(|| self.vae_config.as_ref().map(|c| c.latent_channels))
            .unwrap_or(128);
        let seq_len = lat_f * lat_h * lat_w;

        // 1. Optional I2V first-frame conditioning (staged: runs & unloads VAE before transformer).
        let cond_first = if let Some(ref img_path) = request.image_path {
            if let Some(cb) = on_event.as_deref_mut() {
                cb(VideoEvent::Stage(VideoStage::EncodingCondition));
            }
            if self.vae.is_none() {
                self.vae = Some(self.load_vae()?);
            }
            let frame = load_image_ndhwc_frame(img_path, request.width, request.height)?;
            let vae = self.vae.as_ref().expect("just loaded");
            let encoded = if vae.has_full_encoder() {
                vae.encode_mode(&frame)?
            } else {
                vae.encode_first_frame_approx(&frame, lat_h as i32, lat_w as i32)
            };
            let tokens = encoded.reshape(&[1, (lat_h * lat_w) as i32, c_lat as i32]);
            tokens.eval();
            if self.config.staged {
                self.vae = None;
                clear_cache();
            }
            Some(tokens)
        } else {
            None
        };

        // 2. Load transformer & denoise.
        if self.transformer.is_none() {
            self.transformer = Some(self.load_transformer()?);
        }
        let noise_vec = deterministic_gaussian_noise(seq_len * c_lat, request.seed);
        let init_latents = Array::from_f32_slice(&noise_vec, &[1, seq_len as i32, c_lat as i32]);

        let latents = self.denoise_latents(
            request,
            pos_emb,
            neg_emb,
            init_latents,
            cond_first.as_ref(),
            [lat_f, lat_h, lat_w],
            on_event.as_deref_mut(),
        )?;

        if self.config.staged {
            self.transformer = None;
            clear_cache();
        }

        // 3. Load VAE & decode (honoring `config.vae_tiling`).
        if let Some(cb) = on_event.as_deref_mut() {
            cb(VideoEvent::Stage(VideoStage::DecodingVideo));
        }
        if self.vae.is_none() {
            self.vae = Some(self.load_vae()?);
        }
        let vae = self.vae.as_ref().expect("just loaded");
        let latents_ndhwc =
            latents.reshape(&[1, lat_f as i32, lat_h as i32, lat_w as i32, c_lat as i32]);
        let decoded = vae.decode_with_tiling(&latents_ndhwc, self.config.vae_tiling)?;
        decoded.eval();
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
            variant: WanVariant::LtxVideo,
            width: out_w,
            height: out_h,
            num_frames: out_frames,
            fps: request.fps,
            seed: request.seed,
            elapsed_secs: start.elapsed().as_secs_f64(),
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn denoise_latents<'cb>(
        &self,
        request: &WanRequest,
        pos_emb: &Array,
        neg_emb: Option<&Array>,
        mut latents: Array,
        cond_first: Option<&Array>,
        [lat_f, lat_h, lat_w]: [usize; 3],
        mut on_event: Option<&mut (dyn FnMut(VideoEvent) + 'cb)>,
    ) -> Result<Array> {
        let frame_tokens = lat_h * lat_w;
        let seq_len = lat_f * frame_tokens;
        let mut sched = FlowMatchEulerDiscreteScheduler::new(self.scheduler_config.clone());
        let mu = self
            .scheduler_config
            .use_dynamic_shifting
            .then(|| pmetal_image::calculate_dynamic_shift(seq_len, &self.scheduler_config));
        sched.set_timesteps(request.num_inference_steps, mu)?;
        let total = sched.timesteps().len();

        if let Some(cb) = on_event.as_deref_mut() {
            cb(VideoEvent::Stage(VideoStage::DenoisingHighNoise));
        }

        for (step_idx, &sigma) in sched.timesteps().to_vec().iter().enumerate() {
            if let Some(c0) = cond_first {
                latents = clamp_first_frame(&latents, c0, lat_f, frame_tokens, seq_len);
            }

            let dit = self.transformer.as_ref().expect("loaded");
            let ts = Array::from_f32_slice(&[sigma], &[1]);
            let v_cond = dit.forward(&latents, pos_emb, &ts, [lat_f, lat_h, lat_w])?;
            let velocity = if let Some(ne) = neg_emb
                && request.guidance_scale > 1.0
            {
                let v_uncond = dit.forward(&latents, ne, &ts, [lat_f, lat_h, lat_w])?;
                let scale = Array::from_f32(request.guidance_scale);
                v_uncond.add(&v_cond.subtract(&v_uncond).multiply(&scale))
            } else {
                v_cond
            };
            latents = sched.step(&velocity, step_idx, &latents)?;
            latents.eval();

            if let Some(cb) = on_event.as_deref_mut() {
                cb(VideoEvent::Step {
                    step: step_idx + 1,
                    total_steps: total,
                    timestep: sigma,
                    expert: 1,
                });
            }
        }

        // Re-clamp frame 0 after the final Euler step (matching WanVideoPipeline).
        if let Some(c0) = cond_first {
            latents = clamp_first_frame(&latents, c0, lat_f, frame_tokens, seq_len);
            latents.eval();
        }
        Ok(latents)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_image::{T5Config, T5EncoderModel};
    use std::collections::HashMap;

    #[test]
    fn tiny_ltx_dit_and_vae_end_to_end_gif() {
        let dir = tempfile::tempdir().unwrap();
        let out_gif = dir.path().join("ltx_test.gif");

        let t5_cfg = T5Config {
            model_type: Some("t5".to_string()),
            vocab_size: 16,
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
        let mut t5_w = HashMap::new();
        t5_w.insert(
            "shared.weight".into(),
            Array::ones(&[16, 16], Dtype::Float32.as_i32()),
        );
        for k in ["q", "k", "v", "o"] {
            t5_w.insert(
                format!("encoder.block.0.layer.0.SelfAttention.{k}.weight"),
                Array::ones(&[16, 16], Dtype::Float32.as_i32()).multiply(&Array::from_f32(0.02)),
            );
        }
        t5_w.insert(
            "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight".into(),
            Array::zeros(&[8, 4], Dtype::Float32.as_i32()),
        );
        t5_w.insert(
            "encoder.block.0.layer.0.layer_norm.weight".into(),
            Array::ones(&[16], Dtype::Float32.as_i32()),
        );
        t5_w.insert(
            "encoder.block.0.layer.1.layer_norm.weight".into(),
            Array::ones(&[16], Dtype::Float32.as_i32()),
        );
        t5_w.insert(
            "encoder.block.0.layer.1.DenseReluDense.wi_0.weight".into(),
            Array::ones(&[24, 16], Dtype::Float32.as_i32()).multiply(&Array::from_f32(0.02)),
        );
        t5_w.insert(
            "encoder.block.0.layer.1.DenseReluDense.wi_1.weight".into(),
            Array::ones(&[24, 16], Dtype::Float32.as_i32()).multiply(&Array::from_f32(0.02)),
        );
        t5_w.insert(
            "encoder.block.0.layer.1.DenseReluDense.wo.weight".into(),
            Array::ones(&[16, 24], Dtype::Float32.as_i32()).multiply(&Array::from_f32(0.02)),
        );
        t5_w.insert(
            "encoder.final_layer_norm.weight".into(),
            Array::ones(&[16], Dtype::Float32.as_i32()),
        );
        let t5 = T5EncoderModel::from_tensors(
            t5_cfg,
            &mut t5_w,
            None,
            Dtype::Float32,
            pmetal_image::QuantizationMode::None,
        )
        .unwrap();

        let dit_cfg = LtxTransformerConfig {
            in_channels: 6,
            out_channels: 6,
            num_attention_heads: 2,
            attention_head_dim: 6,
            num_layers: 1,
            caption_channels: 16,
            cross_attention_dim: 12,
            norm_eps: 1e-6,
            ..Default::default()
        };
        let d = dit_cfg.inner_dim() as i32; // 12
        let mut dw = HashMap::new();
        let insert_lin = |m: &mut HashMap<String, Array>, p: &str, r: i32, c: i32| {
            m.insert(
                format!("{p}.weight"),
                Array::ones(&[r, c], Dtype::Float32.as_i32()).multiply(&Array::from_f32(0.02)),
            );
            m.insert(
                format!("{p}.bias"),
                Array::zeros(&[r], Dtype::Float32.as_i32()),
            );
        };
        insert_lin(&mut dw, "proj_in", d, 6);
        insert_lin(&mut dw, "caption_projection.linear_1", 12, 16);
        insert_lin(&mut dw, "caption_projection.linear_2", 12, 12);
        insert_lin(&mut dw, "time_embed.emb.timestep_embedder.linear_1", d, 256);
        insert_lin(&mut dw, "time_embed.emb.timestep_embedder.linear_2", d, d);
        insert_lin(&mut dw, "time_embed.linear", 6 * d, d);
        dw.insert(
            "transformer_blocks.0.scale_shift_table".into(),
            Array::zeros(&[6, d], Dtype::Float32.as_i32()),
        );
        for attn in ["attn1", "attn2"] {
            let p = format!("transformer_blocks.0.{attn}");
            insert_lin(&mut dw, &format!("{p}.to_q"), d, d);
            insert_lin(&mut dw, &format!("{p}.to_k"), d, d);
            insert_lin(&mut dw, &format!("{p}.to_v"), d, d);
            insert_lin(&mut dw, &format!("{p}.to_out.0"), d, d);
        }
        insert_lin(&mut dw, "transformer_blocks.0.ff.net.0.proj", 4 * d, d);
        insert_lin(&mut dw, "transformer_blocks.0.ff.net.2", d, 4 * d);
        dw.insert(
            "scale_shift_table".into(),
            Array::zeros(&[2, d], Dtype::Float32.as_i32()),
        );
        insert_lin(&mut dw, "proj_out", 6, d);
        let dit = LtxTransformer3D::from_tensors(
            dit_cfg,
            &mut dw,
            Dtype::Float32,
            pmetal_image::QuantizationMode::None,
        )
        .unwrap();

        let vae_cfg = LtxVaeConfig {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 6,
            block_out_channels: vec![6],
            layers_per_block: vec![1],
            patch_size: 2,
            spatio_temporal_scaling: vec![false],
            latents_mean: None,
            latents_std: None,
            norm_eps: 1e-6,
        };
        let mut vw = HashMap::new();
        vw.insert(
            "decoder.conv_in.weight".into(),
            Array::ones(&[6, 6, 1, 1, 1], Dtype::Float32.as_i32()).multiply(&Array::from_f32(0.05)),
        );
        vw.insert(
            "decoder.conv_out.weight".into(),
            Array::ones(&[12, 6, 1, 1, 1], Dtype::Float32.as_i32())
                .multiply(&Array::from_f32(0.05)),
        );
        let vae = LtxVae3D::from_tensors(vae_cfg, &mut vw, Dtype::Float32).unwrap();

        let pos = t5
            .forward_ids(&Array::from_slice(&[1i32, 2, 3], &[1, 3]), None)
            .unwrap();
        let mut pipe = LtxVideoPipeline::from_parts(t5, dit, vae);
        let mut req = WanRequest::new("flying drone");
        req.width = 4;
        req.height = 4;
        req.num_frames = 2;
        req.num_inference_steps = 2;
        req.guidance_scale = 1.0;
        req.fps = 8.0;
        req.output_path = out_gif.clone();

        let report = pipe
            .generate_from_embeddings(&req, &pos, None, None, Instant::now())
            .unwrap();
        assert_eq!(report.variant, WanVariant::LtxVideo);
        assert!(out_gif.is_file());
    }

    #[test]
    fn load_ltx_scheduler_config_reads_file_and_falls_back_to_default() {
        let dir = tempfile::tempdir().unwrap();
        let default_cfg = load_ltx_scheduler_config(dir.path()).unwrap();
        assert_eq!(default_cfg.shift, 1.0);
        assert!(!default_cfg.use_dynamic_shifting);

        let sched_dir = dir.path().join("scheduler");
        std::fs::create_dir_all(&sched_dir).unwrap();
        std::fs::write(
            sched_dir.join("scheduler_config.json"),
            r#"{"num_train_timesteps": 1000, "shift": 3.0, "use_dynamic_shifting": false}"#,
        )
        .unwrap();
        let loaded = load_ltx_scheduler_config(dir.path()).unwrap();
        assert_eq!(loaded.shift, 3.0);

        let mut s_default = FlowMatchEulerDiscreteScheduler::new(default_cfg);
        let mut s_loaded = FlowMatchEulerDiscreteScheduler::new(loaded);
        s_default.set_timesteps(4, None).unwrap();
        s_loaded.set_timesteps(4, None).unwrap();
        assert_ne!(s_default.sigmas(), s_loaded.sigmas());
    }

    #[test]
    fn denoise_latents_preserves_frame_zero_conditioning_after_final_step() {
        let t5_cfg = T5Config {
            model_type: Some("t5".to_string()),
            vocab_size: 8,
            d_model: 8,
            d_kv: 4,
            d_ff: 12,
            num_layers: 1,
            num_heads: 2,
            relative_attention_num_buckets: 4,
            relative_attention_max_distance: 8,
            layer_norm_epsilon: 1e-6,
            dense_act_fn: "gelu_new".to_string(),
            feed_forward_proj: Some("gated-gelu".to_string()),
            is_gated_act: true,
            pad_token_id: 0,
            eos_token_id: 1,
        };
        let mut t5_w = HashMap::new();
        t5_w.insert(
            "shared.weight".into(),
            Array::ones(&[8, 8], Dtype::Float32.as_i32()),
        );
        for k in ["q", "k", "v", "o"] {
            t5_w.insert(
                format!("encoder.block.0.layer.0.SelfAttention.{k}.weight"),
                Array::zeros(&[8, 8], Dtype::Float32.as_i32()),
            );
        }
        t5_w.insert(
            "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight".into(),
            Array::zeros(&[4, 2], Dtype::Float32.as_i32()),
        );
        t5_w.insert(
            "encoder.block.0.layer.0.layer_norm.weight".into(),
            Array::ones(&[8], Dtype::Float32.as_i32()),
        );
        t5_w.insert(
            "encoder.block.0.layer.1.layer_norm.weight".into(),
            Array::ones(&[8], Dtype::Float32.as_i32()),
        );
        t5_w.insert(
            "encoder.block.0.layer.1.DenseReluDense.wi_0.weight".into(),
            Array::zeros(&[12, 8], Dtype::Float32.as_i32()),
        );
        t5_w.insert(
            "encoder.block.0.layer.1.DenseReluDense.wi_1.weight".into(),
            Array::zeros(&[12, 8], Dtype::Float32.as_i32()),
        );
        t5_w.insert(
            "encoder.block.0.layer.1.DenseReluDense.wo.weight".into(),
            Array::zeros(&[8, 12], Dtype::Float32.as_i32()),
        );
        t5_w.insert(
            "encoder.final_layer_norm.weight".into(),
            Array::ones(&[8], Dtype::Float32.as_i32()),
        );
        let t5 = T5EncoderModel::from_tensors(
            t5_cfg,
            &mut t5_w,
            None,
            Dtype::Float32,
            pmetal_image::QuantizationMode::None,
        )
        .unwrap();

        let dit_cfg = LtxTransformerConfig {
            in_channels: 4,
            out_channels: 4,
            num_attention_heads: 2,
            attention_head_dim: 2,
            num_layers: 1,
            caption_channels: 8,
            cross_attention_dim: 4,
            norm_eps: 1e-6,
            ..Default::default()
        };
        let d = dit_cfg.inner_dim() as i32; // 4
        let mut dw = HashMap::new();
        let insert_lin = |m: &mut HashMap<String, Array>, p: &str, r: i32, c: i32, bias: f32| {
            m.insert(
                format!("{p}.weight"),
                Array::zeros(&[r, c], Dtype::Float32.as_i32()),
            );
            m.insert(
                format!("{p}.bias"),
                Array::full(&[r], bias, Dtype::Float32.as_i32()),
            );
        };
        insert_lin(&mut dw, "proj_in", d, 4, 0.0);
        insert_lin(&mut dw, "caption_projection.linear_1", 4, 8, 0.0);
        insert_lin(&mut dw, "caption_projection.linear_2", 4, 4, 0.0);
        insert_lin(
            &mut dw,
            "time_embed.emb.timestep_embedder.linear_1",
            d,
            256,
            0.0,
        );
        insert_lin(
            &mut dw,
            "time_embed.emb.timestep_embedder.linear_2",
            d,
            d,
            0.0,
        );
        insert_lin(&mut dw, "time_embed.linear", 6 * d, d, 0.0);
        dw.insert(
            "transformer_blocks.0.scale_shift_table".into(),
            Array::zeros(&[6, d], Dtype::Float32.as_i32()),
        );
        for attn in ["attn1", "attn2"] {
            let p = format!("transformer_blocks.0.{attn}");
            insert_lin(&mut dw, &format!("{p}.to_q"), d, d, 0.0);
            insert_lin(&mut dw, &format!("{p}.to_k"), d, d, 0.0);
            insert_lin(&mut dw, &format!("{p}.to_v"), d, d, 0.0);
            insert_lin(&mut dw, &format!("{p}.to_out.0"), d, d, 0.0);
        }
        insert_lin(&mut dw, "transformer_blocks.0.ff.net.0.proj", 4 * d, d, 0.0);
        insert_lin(&mut dw, "transformer_blocks.0.ff.net.2", d, 4 * d, 0.0);
        dw.insert(
            "scale_shift_table".into(),
            Array::zeros(&[2, d], Dtype::Float32.as_i32()),
        );
        // Non-zero bias guarantees non-zero velocity so frame 0 would drift if unclamped.
        insert_lin(&mut dw, "proj_out", 4, d, 2.5);
        let dit = LtxTransformer3D::from_tensors(
            dit_cfg,
            &mut dw,
            Dtype::Float32,
            pmetal_image::QuantizationMode::None,
        )
        .unwrap();

        let vae_cfg = LtxVaeConfig {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 4,
            block_out_channels: vec![4],
            layers_per_block: vec![1],
            patch_size: 1,
            spatio_temporal_scaling: vec![false],
            latents_mean: None,
            latents_std: None,
            norm_eps: 1e-6,
        };
        let mut vw = HashMap::new();
        vw.insert(
            "decoder.conv_in.weight".into(),
            Array::zeros(&[4, 4, 1, 1, 1], Dtype::Float32.as_i32()),
        );
        vw.insert(
            "decoder.conv_out.weight".into(),
            Array::zeros(&[3, 4, 1, 1, 1], Dtype::Float32.as_i32()),
        );
        let vae = LtxVae3D::from_tensors(vae_cfg, &mut vw, Dtype::Float32).unwrap();

        let pipe = LtxVideoPipeline::from_parts(t5, dit, vae);
        let pos = Array::zeros(&[1, 2, 8], Dtype::Float32.as_i32());
        let mut req = WanRequest::new("test");
        req.num_inference_steps = 2;
        req.guidance_scale = 1.0;

        let lat_f = 2usize;
        let lat_h = 2usize;
        let lat_w = 2usize;
        let frame_tokens = lat_h * lat_w;
        let init = Array::zeros(
            &[1, (lat_f * frame_tokens) as i32, 4],
            Dtype::Float32.as_i32(),
        );
        let cond_vals: Vec<f32> = (0..(frame_tokens * 4))
            .map(|i| 0.25 * (i as f32 + 1.0))
            .collect();
        let cond_first = Array::from_f32_slice(&cond_vals, &[1, frame_tokens as i32, 4]);

        let out = pipe
            .denoise_latents(
                &req,
                &pos,
                None,
                init,
                Some(&cond_first),
                [lat_f, lat_h, lat_w],
                None,
            )
            .unwrap();
        out.eval();
        let f0 = ops::slice_axis(&out, 1, 0, frame_tokens as i32);
        let f1 = ops::slice_axis(&out, 1, frame_tokens as i32, (lat_f * frame_tokens) as i32);
        f0.eval();
        f1.eval();
        assert_eq!(f0.as_slice::<f32>(), cond_vals.as_slice());
        assert!(f1.as_slice::<f32>().iter().any(|&v| v.abs() > 1e-3));
    }

    #[test]
    fn staged_ltx_reads_vae_and_transformer_config_without_loading_weights() {
        let dir = tempfile::tempdir().unwrap();
        let tx_dir = dir.path().join("transformer");
        let vae_dir = dir.path().join("vae");
        std::fs::create_dir_all(&tx_dir).unwrap();
        std::fs::create_dir_all(&vae_dir).unwrap();
        std::fs::write(
            tx_dir.join("config.json"),
            r#"{"in_channels": 16, "out_channels": 16}"#,
        )
        .unwrap();
        std::fs::write(
            vae_dir.join("config.json"),
            r#"{"latent_channels": 16, "patch_size": 4, "spatio_temporal_scaling": [true, true, false]}"#,
        )
        .unwrap();

        let cfg = WanPipelineConfig {
            staged: true,
            ..WanPipelineConfig::default()
        };
        let pipe = LtxVideoPipeline::from_dir(dir.path(), cfg).unwrap();
        assert!(pipe.vae.is_none());
        assert!(pipe.transformer.is_none());
        assert_eq!(pipe.vae_config.as_ref().unwrap().spatial_scale_factor(), 16);
        assert_eq!(pipe.vae_config.as_ref().unwrap().temporal_scale_factor(), 4);
        assert_eq!(pipe.transformer_config.as_ref().unwrap().in_channels, 16);
    }
}
