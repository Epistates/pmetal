//! Text-to-image and image-to-image CLI handler (`pmetal image`).

use std::path::{Path, PathBuf};

use pmetal_core::jobs::ImageSpec;
use pmetal_image::{
    FluxGenerationOptions, FluxPipeline, LoraSpec, QuantizationMode, resolve_bundle_dir_and_gguf,
};

pub(crate) async fn run_image(spec: ImageSpec) -> anyhow::Result<()> {
    let quant: QuantizationMode = spec.quant.parse().map_err(anyhow::Error::msg)?;
    let loras: Vec<LoraSpec> = spec
        .lora
        .iter()
        .map(|s| s.parse())
        .collect::<pmetal_image::Result<_>>()?;
    let explicit_gguf = spec.transformer_gguf.as_deref().map(Path::new);
    let (model_dir, resolved_gguf) =
        if let Some(pair) = resolve_bundle_dir_and_gguf(Path::new(&spec.model), explicit_gguf) {
            pair
        } else {
            let resolved = pmetal_hub::resolve_model_path(&spec.model, None, None).await?;
            (resolved, explicit_gguf.map(Path::to_path_buf))
        };
    let profile = crate::commands::preflight_model_dir(&model_dir, Some("image_gen"), &spec.model)?;
    if !profile.capabilities.supports_guidance_embeds && (spec.guidance_scale - 3.5).abs() > 1e-3 {
        eprintln!(
            "Warning: {} has embedded guidance disabled (`guidance_embeds = false`); --guidance-scale {} will be ignored",
            profile.family, spec.guidance_scale
        );
    }

    let opts = FluxGenerationOptions {
        width: spec.width,
        height: spec.height,
        num_inference_steps: spec.steps,
        guidance_scale: spec.guidance_scale,
        seed: spec.seed,
    };
    let output_path = PathBuf::from(&spec.output);
    let input_path = spec.input.map(PathBuf::from);
    let prompt = spec.prompt;
    let strength = spec.strength;

    tokio::task::spawn_blocking(move || -> anyhow::Result<()> {
        let pipeline = FluxPipeline::from_dir(&model_dir, quant, resolved_gguf.as_deref(), &loras)?;
        let rgb = if let Some(ref in_path) = input_path {
            pipeline.img2img_file(in_path, &prompt, strength, &opts)?
        } else {
            pipeline.generate(&prompt, &opts)?
        };
        if let Some(parent) = output_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        rgb.save(&output_path)?;
        println!(
            "Saved {}x{} image to {}",
            rgb.width(),
            rgb.height(),
            output_path.display()
        );
        Ok(())
    })
    .await??;

    Ok(())
}
