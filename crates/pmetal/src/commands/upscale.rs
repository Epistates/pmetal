//! `pmetal upscale`: Kandinsky ImageSR 2.0 super-resolution.

use anyhow::{Context, bail};
use pmetal_image::{KandinskyImageSrPipeline, UpscaleOptions};
use std::path::Path;

use crate::cli::upscale::UpscaleArgs;

pub(crate) async fn run_upscale(args: UpscaleArgs) -> anyhow::Result<()> {
    let dir = pmetal_hub::resolve_model_path(&args.model, None, None).await?;
    if !dir.join("model_index.json").is_file() {
        bail!(
            "--model {} does not look like a Kandinsky ImageSR Diffusers bundle: {} has no model_index.json",
            args.model,
            dir.display()
        );
    }

    let pipe = KandinskyImageSrPipeline::from_dir(&dir, args.quant)
        .with_context(|| format!("failed to load Kandinsky ImageSR model '{}'", args.model))?;

    let options = UpscaleOptions {
        upscale_factor: args.upscale_factor,
        creativity: args.creativity,
        one_step_t: args.one_step_t,
        tile_size: None,
        overlap: args.overlap,
    };

    let mut progress = |p: pmetal_image::TileProgress| {
        println!(
            "  tile {}/{} finished in {:.2} s",
            p.tile_index, p.total_tiles, p.elapsed_secs
        );
    };

    let report = pipe
        .upscale_file(
            Path::new(&args.input),
            Path::new(&args.output),
            &options,
            Some(&mut progress),
        )
        .with_context(|| format!("failed to upscale '{}'", args.input))?;

    println!(
        "Wrote {} ({}x{} -> {}x{}, x{}, t={:.4}, {} tiles) in {:.2} s (active MLX {:.1} MiB)",
        args.output,
        report.input_size.0,
        report.input_size.1,
        report.output_size.0,
        report.output_size.1,
        report.upscale_factor,
        report.timestep,
        report.tiles,
        report.elapsed_secs,
        report.active_memory_bytes as f64 / (1024.0 * 1024.0),
    );
    Ok(())
}
