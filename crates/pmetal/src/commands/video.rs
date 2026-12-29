//! `pmetal video`: native Apple Silicon Wan2.1 / Wan2.2 video generation.

use std::path::Path;

use anyhow::Context;
use pmetal_core::jobs::VideoSpec;
use pmetal_hub::DownloadOptions;
use pmetal_video::{
    LtxVideoPipeline, VideoEvent, VideoStage, WanPipelineConfig, WanPrecision, WanRequest,
    WanSchedulerKind, WanVideoPipeline, is_ltx_video_dir,
};

fn parse_scheduler(raw: &str) -> anyhow::Result<WanSchedulerKind> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(WanSchedulerKind::Auto),
        "unipc" => Ok(WanSchedulerKind::UniPc),
        "euler" => Ok(WanSchedulerKind::Euler),
        other => anyhow::bail!("unsupported scheduler `{other}`; expected auto, unipc, or euler"),
    }
}

pub(crate) async fn run_video(spec: VideoSpec) -> anyhow::Result<()> {
    let output_path = crate::commands::validate_output_path(&spec.output, "--output")?;
    let precision = WanPrecision::from_label(&spec.precision).map_err(anyhow::Error::msg)?;
    let scheduler = parse_scheduler(&spec.scheduler)?;

    let cfg = WanPipelineConfig {
        precision,
        staged: !spec.no_staged,
        scheduler,
        flow_shift: spec.flow_shift,
        vae_tiling: spec.vae_tiling,
    };

    let local = Path::new(&spec.model);
    let model_dir = if local.is_dir() && local.join("model_index.json").is_file() {
        tracing::info!("Loading Wan bundle from {}", local.display());
        local.to_path_buf()
    } else {
        tracing::info!("Resolving Wan bundle '{}'", spec.model);
        pmetal_hub::resolve_model_path_with(&spec.model, &DownloadOptions::default())
            .await
            .with_context(|| format!("failed to resolve Wan model '{}'", spec.model))?
    };

    let profile = crate::commands::preflight_model_dir(&model_dir, Some("video"), &spec.model)?;
    if let Some(div) = profile.capabilities.dimension_divisor
        && (!spec.width.is_multiple_of(div) || !spec.height.is_multiple_of(div))
    {
        anyhow::bail!(
            "{} requires --width and --height divisible by {div} (got {}x{})",
            profile.family,
            spec.width,
            spec.height
        );
    }
    if spec.image.is_some()
        && profile.category == pmetal_core::ModelCategory::Video
        && !profile.capabilities.supports_image_cond
    {
        anyhow::bail!(
            "{} is a text-to-video model and does not support --image",
            profile.family
        );
    }
    if spec.image.is_none() && profile.capabilities.requires_image_cond {
        anyhow::bail!(
            "{} is an image-to-video model and requires --image",
            profile.family
        );
    }
    if spec.last_image.is_some() && !profile.capabilities.supports_last_image {
        tracing::warn!(
            "--last-image is only supported on dual-image I2V models; ignored by {}",
            profile.family
        );
    }
    if spec.guidance_scale_2.is_some() && !profile.capabilities.dual_guidance {
        tracing::warn!(
            "--guidance-scale-2 applies only to dual-expert MoE Wan2.2-A14B models; ignored by {}",
            profile.family
        );
    }

    let mut request = WanRequest::new(spec.prompt);
    request.negative_prompt = spec.negative_prompt;
    request.image_path = spec.image.map(Into::into);
    request.last_image_path = spec.last_image.map(Into::into);
    request.output_path = output_path;
    request.width = spec.width;
    request.height = spec.height;
    request.num_frames = spec.num_frames;
    request.fps = spec.fps;
    request.num_inference_steps = spec.steps;
    request.guidance_scale = spec.guidance_scale;
    request.guidance_scale_2 = spec.guidance_scale_2;
    request.max_sequence_length = spec.max_sequence_length;
    request.seed = spec.seed;
    request.video_codec = spec.video_codec;
    request.video_crf = spec.video_crf;

    let report = tokio::task::spawn_blocking(move || {
        let mut on_event = |ev: VideoEvent| match ev {
            VideoEvent::Stage(stage) => {
                let label = match stage {
                    VideoStage::EncodingText => "Encoding prompt...",
                    VideoStage::EncodingCondition => "Encoding conditioning image(s)...",
                    VideoStage::DenoisingHighNoise => {
                        "Denoising latents (expert 1 / high-noise)..."
                    }
                    VideoStage::DenoisingLowNoise => "Denoising latents (expert 2 / low-noise)...",
                    VideoStage::DecodingVideo => "Decoding latents via causal 3D VAE...",
                    VideoStage::WritingOutput => "Writing output frames...",
                };
                println!("{label}");
            }
            VideoEvent::Step {
                step,
                total_steps,
                timestep,
                expert,
            } => {
                if step == 1 || step == total_steps || step % 5 == 0 {
                    println!("Step {step}/{total_steps} (t={timestep:.3}, expert={expert})");
                }
            }
        };

        let report = if is_ltx_video_dir(&model_dir) {
            let mut ltx = LtxVideoPipeline::from_dir(&model_dir, cfg).with_context(|| {
                format!(
                    "failed to load LTX-Video bundle from {}",
                    model_dir.display()
                )
            })?;
            println!("Loaded LTX-Video pipeline from {}", model_dir.display());
            ltx.generate(&request, Some(&mut on_event))?
        } else {
            let mut pipeline = WanVideoPipeline::from_dir(&model_dir, cfg).with_context(|| {
                format!("failed to load Wan bundle from {}", model_dir.display())
            })?;
            println!("Loaded Wan variant: {}", pipeline.variant().as_str());
            pipeline.generate(&request, Some(&mut on_event))?
        };
        Ok::<_, anyhow::Error>(report)
    })
    .await
    .context("video generation task panicked")??;

    println!(
        "Wrote {}x{} {} frames @ {:.1} fps ({}) to {} in {:.2}s",
        report.width,
        report.height,
        report.num_frames,
        report.fps,
        report.variant.as_str(),
        report.output_path.display(),
        report.elapsed_secs
    );
    Ok(())
}
