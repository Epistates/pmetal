//! `pmetal upscale`: Kandinsky ImageSR 2.0 super-resolution (single file or batch directory).

use std::path::{Path, PathBuf};

use anyhow::{Context, bail};
use pmetal_core::jobs::UpscaleSpec;
use pmetal_image::{
    BitDepth, ColorFix, KandinskyImageSrPipeline, LoraSpec, QuantizationMode, UpscaleOptions,
    VideoUpscaleOptions, is_gif_path, is_video_path, resolve_bundle_dir_and_gguf,
};

fn is_supported_media(path: &Path) -> bool {
    if is_gif_path(path) || is_video_path(path) {
        return true;
    }
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "png" | "jpg" | "jpeg" | "webp" | "tif" | "tiff" | "bmp"
    )
}

fn collect_input_files(input: &Path) -> anyhow::Result<Vec<PathBuf>> {
    if !input.is_dir() {
        return Ok(vec![input.to_path_buf()]);
    }
    let mut files = Vec::new();
    for entry in std::fs::read_dir(input)? {
        let p = entry?.path();
        if p.is_file() && is_supported_media(&p) {
            files.push(p);
        }
    }
    files.sort();
    if files.is_empty() {
        bail!(
            "no supported image/GIF/video files found in {}",
            input.display()
        );
    }
    Ok(files)
}

pub(crate) async fn run_upscale(spec: UpscaleSpec) -> anyhow::Result<()> {
    let quant: QuantizationMode = spec.quant.parse().map_err(anyhow::Error::msg)?;
    let color_fix: ColorFix = spec.color_fix.parse().map_err(anyhow::Error::msg)?;
    let bit_depth = BitDepth::from_u8(spec.bit_depth)?;
    let loras: Vec<LoraSpec> = spec
        .lora
        .iter()
        .map(|s| s.parse())
        .collect::<pmetal_image::Result<_>>()?;
    let explicit_gguf = spec.transformer_gguf.as_deref().map(Path::new);
    const DEFAULT_UPSCALE_MODEL: &str = "kandinskylab/Kandinsky-ImageSR-2.0";

    let (dir, resolved_gguf) =
        if let Some(pair) = resolve_bundle_dir_and_gguf(Path::new(&spec.model), explicit_gguf) {
            pair
        } else if spec.model == DEFAULT_UPSCALE_MODEL
            && let Some(gguf_path) = explicit_gguf
            && let Some(pair) = resolve_bundle_dir_and_gguf(gguf_path, explicit_gguf)
        {
            pair
        } else {
            let resolved = pmetal_hub::resolve_model_path(&spec.model, None, None).await?;
            (resolved, explicit_gguf.map(Path::to_path_buf))
        };

    if !dir.join("model_index.json").is_file() {
        bail!(
            "--model {} does not look like a Kandinsky ImageSR Diffusers bundle: {} has no model_index.json",
            spec.model,
            dir.display()
        );
    }

    let pipe = KandinskyImageSrPipeline::from_dir_with_options(
        &dir,
        quant,
        resolved_gguf.as_deref(),
        &loras,
    )
    .with_context(|| format!("failed to load Kandinsky ImageSR model '{}'", spec.model))?;

    if let Some(save_dir) = spec.save_quantized.as_deref() {
        let out_dir = Path::new(save_dir);
        pipe.save_quantized(out_dir)
            .with_context(|| format!("failed to save bundle to '{}'", out_dir.display()))?;
        println!("Saved ready-to-load bundle to {}", out_dir.display());
    }

    let options = UpscaleOptions {
        upscale_factor: spec.upscale_factor,
        creativity: spec.creativity,
        one_step_t: spec.one_step_t,
        tile_size: None,
        overlap: spec.overlap,
        color_fix,
        bit_depth,
        quality: spec.quality,
        target_width: spec.target_width,
        target_height: spec.target_height,
        staged: spec.staged,
        vae_tiling: spec.vae_tiling,
        vae_tile_size: spec.vae_tile_size,
        recursive_passes: spec.recursive as usize,
        profile: spec.profile,
    };
    let video_options = VideoUpscaleOptions {
        upscale: options.clone(),
        video_codec: spec.video_codec.clone(),
        video_crf: spec.video_crf,
        fps: spec.fps,
        max_frames: spec.max_frames,
        keep_audio: !spec.no_audio,
        ..VideoUpscaleOptions::default()
    };

    let input_path = Path::new(&spec.input);
    let output_path = Path::new(&spec.output);
    let inputs = collect_input_files(input_path)?;
    let batch_mode = input_path.is_dir();
    if batch_mode {
        std::fs::create_dir_all(output_path)?;
    }

    for (idx, file_in) in inputs.iter().enumerate() {
        let file_out = if batch_mode {
            let name = file_in
                .file_name()
                .ok_or_else(|| anyhow::anyhow!("invalid filename: {}", file_in.display()))?;
            output_path.join(name)
        } else {
            output_path.to_path_buf()
        };

        if batch_mode {
            println!("[{}/{}] {}", idx + 1, inputs.len(), file_in.display());
        }

        if is_gif_path(file_in) {
            let mut progress = |p: pmetal_image::FrameProgress| {
                let total = p.total_frames.map(|t| format!("/{t}")).unwrap_or_default();
                println!(
                    "  frame {}{} finished in {:.2} s",
                    p.frame_index, total, p.elapsed_secs
                );
            };
            let rep = pipe
                .upscale_gif_file(file_in, &file_out, &video_options, Some(&mut progress))
                .with_context(|| format!("failed to upscale GIF '{}'", file_in.display()))?;
            println!(
                "Wrote {} ({}x{} -> {}x{}, x{} x{} passes, {} frames @ {:.2} fps) in {:.2} s (active MLX {:.1} MiB)",
                file_out.display(),
                rep.input_size.0,
                rep.input_size.1,
                rep.output_size.0,
                rep.output_size.1,
                rep.upscale_factor,
                rep.recursive_passes,
                rep.frames,
                rep.fps,
                rep.elapsed_secs,
                rep.active_memory_bytes as f64 / (1024.0 * 1024.0),
            );
            continue;
        }

        if is_video_path(file_in) {
            let mut progress = |p: pmetal_image::FrameProgress| {
                let total = p.total_frames.map(|t| format!("/{t}")).unwrap_or_default();
                println!(
                    "  frame {}{} finished in {:.2} s",
                    p.frame_index, total, p.elapsed_secs
                );
            };
            let rep = pipe
                .upscale_video_file(file_in, &file_out, &video_options, Some(&mut progress))
                .with_context(|| format!("failed to upscale video '{}'", file_in.display()))?;
            println!(
                "Wrote {} ({}x{} -> {}x{}, x{} x{} passes, {} frames @ {:.2} fps, audio={}) in {:.2} s (active MLX {:.1} MiB)",
                file_out.display(),
                rep.input_size.0,
                rep.input_size.1,
                rep.output_size.0,
                rep.output_size.1,
                rep.upscale_factor,
                rep.recursive_passes,
                rep.frames,
                rep.fps,
                if rep.has_audio { "kept" } else { "none" },
                rep.elapsed_secs,
                rep.active_memory_bytes as f64 / (1024.0 * 1024.0),
            );
            continue;
        }

        let mut progress = |p: pmetal_image::TileProgress| {
            if p.total_passes > 1 {
                println!(
                    "  pass {}/{} tile {}/{} finished in {:.2} s",
                    p.pass_index, p.total_passes, p.tile_index, p.total_tiles, p.elapsed_secs
                );
            } else {
                println!(
                    "  tile {}/{} finished in {:.2} s",
                    p.tile_index, p.total_tiles, p.elapsed_secs
                );
            }
        };

        let report = pipe
            .upscale_file(file_in, &file_out, &options, Some(&mut progress))
            .with_context(|| format!("failed to upscale '{}'", file_in.display()))?;

        let passes_note = if report.passes > 1 {
            format!(" x{} passes", report.passes)
        } else {
            String::new()
        };
        println!(
            "Wrote {} ({}x{} -> {}x{}, x{}{}, t={:.4}, {} tiles) in {:.2} s (active MLX {:.1} MiB)",
            file_out.display(),
            report.input_size.0,
            report.input_size.1,
            report.output_size.0,
            report.output_size.1,
            report.upscale_factor,
            passes_note,
            report.timestep,
            report.tiles,
            report.elapsed_secs,
            report.active_memory_bytes as f64 / (1024.0 * 1024.0),
        );
        if let Some(prof) = report.profile {
            println!(
                "  profile: load={:.2} s  vae_encode={:.2} s  dit={:.2} s  vae_decode={:.2} s  cpu={:.2} s  peak_mlx={:.1} MiB",
                prof.load_secs,
                prof.vae_encode_secs,
                prof.dit_secs,
                prof.vae_decode_secs,
                prof.cpu_secs,
                prof.peak_memory_bytes as f64 / (1024.0 * 1024.0),
            );
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_supported_media_and_collect_input_files_filter_directory() {
        assert!(is_supported_media(Path::new("photo.png")));
        assert!(is_supported_media(Path::new("PHOTO.JPEG")));
        assert!(is_supported_media(Path::new("anim.gif")));
        assert!(!is_supported_media(Path::new("notes.txt")));
        assert!(!is_supported_media(Path::new("no_ext")));

        let tmp = tempfile::tempdir().unwrap();
        assert!(collect_input_files(tmp.path()).is_err());

        std::fs::write(tmp.path().join("readme.txt"), b"ignore").unwrap();
        assert!(collect_input_files(tmp.path()).is_err());

        std::fs::write(tmp.path().join("b.png"), b"").unwrap();
        std::fs::write(tmp.path().join("a.jpg"), b"").unwrap();
        let files = collect_input_files(tmp.path()).unwrap();
        assert_eq!(
            files,
            vec![tmp.path().join("a.jpg"), tmp.path().join("b.png")]
        );

        let single = tmp.path().join("single.webp");
        assert_eq!(collect_input_files(&single).unwrap(), vec![single]);
    }
}
