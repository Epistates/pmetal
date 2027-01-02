# pmetal-image

Run image and video super-resolution and latent diffusion pipelines on Apple Silicon using MLX and custom Metal kernels.

## Capabilities

- **Kandinsky ImageSR 2.0 (`KandinskyImageSrPipeline`)**:
  - Loads baked bundles (`Kandinsky-ImageSR-2.0`), Diffusers bundles (`Kandinsky-ImageSR-2.0-Diffusers`), GGUF transformers (`from_dir_with_options`, CLI `pmetal upscale --transformer-gguf`), FP8 `e4m3fn` checkpoints, and Diffusers/Kohya LoRA adapters.
  - Custom NHWC `GroupNorm`+`SiLU` and interleaved 3D RoPE Metal kernels alongside shapeless compiled `fused_gelu_erf`, `fused_adaln_modulate`, and `fused_gated_residual` ops from `pmetal-runtime`.
  - CPU/GPU `async_eval` tile overlap, rolling row-band blending, optional staged execution (`UpscaleOptions::staged`, CLI `--staged`), tiled VAE encode/decode (`vae_tiling`), and explicit stage profiling (`StageProfile`).
  - `None` (BF16), `Q8`, `Q4`, `Mxfp4`, and `Nvfp4` quantization plus `save_quantized()` pre-quantized checkpoint export for sub-second warm reloads.
  - Recursive multi-pass upscaling (`recursive_passes`) with 16-bit intermediate buffers so precision is preserved between passes.
  - RGBA alpha preservation, 8/16-bit depth, ICC profile + JPEG quality preservation, arbitrary aspect-preserving target sizes, and `ColorFix::{Adain, Wavelet}` tone matching.
  - Pure-Rust animated GIF upscaling (with delay & RGBA preservation) and streaming `ffmpeg` pipe video super-resolution with original audio passthrough (`upscale_gif_file`, `upscale_video_file`, `probe_video`).
- **FLUX.1 Latent Diffusion (`FluxPipeline`, `pmetal image`)**:
  - End-to-end prompt-to-image (`generate`, `generate_staged`, `generate_with_progress`) and `img2img` (`img2img`, `img2img_staged`, `img2img_file`) via bundled `ClipTextModel` + `T5EncoderModel` (`text_encoders`, plus `generate_from_embeddings` for precomputed embeddings)
  - `FluxTransformer2D` (dual-stream + single-stream DiT blocks), `FlowMatchEulerDiscreteScheduler`, **TeaCache** step caching (`with_teacache`, `FluxStepCache`), tiled VAE (`with_vae_tiling`), staged text-encoder unloading (`unload_text_encoders`), progress callbacks (`FluxStepProgress`), and GGUF/FP8/LoRA support

## Installation

```toml
[dependencies]
pmetal-image = "0.14"
```

## Quickstart

```rust,no_run
use std::path::Path;
use pmetal_image::{
    BitDepth, ColorFix, KandinskyImageSrPipeline, QuantizationMode,
    UpscaleOptions, VideoUpscaleOptions,
};

fn main() -> pmetal_image::Result<()> {
    let pipe = KandinskyImageSrPipeline::from_dir(
        Path::new("./Kandinsky-ImageSR-2.0"),
        QuantizationMode::Q8,
    )?;

    // Save ready-to-load Q8 bundle for ~0.5 s warm reloads next time:
    pipe.save_quantized(Path::new("./kandinsky-q8"))?;

    // Single image with 2 recursive x2 passes (= x4 total) and Wavelet color fix:
    let _img_report = pipe.upscale_file(
        Path::new("input.png"),
        Path::new("output_4x.png"),
        &UpscaleOptions {
            upscale_factor: 2,
            recursive_passes: 2,
            creativity: Some(4),
            color_fix: ColorFix::Wavelet,
            bit_depth: BitDepth::Bits16,
            ..UpscaleOptions::default()
        },
        None,
    )?;

    // Animated GIF or MP4 video (requires `ffmpeg`/`ffprobe` on PATH for video files):
    let _vid_report = pipe.upscale_video_file(
        Path::new("clip.mp4"),
        Path::new("clip_2x.mp4"),
        &VideoUpscaleOptions {
            upscale: UpscaleOptions {
                upscale_factor: 2,
                color_fix: ColorFix::Wavelet,
                ..UpscaleOptions::default()
            },
            video_codec: "hevc_videotoolbox".to_string(),
            ..VideoUpscaleOptions::default()
        },
        None,
    )?;

    Ok(())
}
```

### GGUF override, LoRA adapters, and animated GIFs

```rust,no_run
use std::path::Path;
use pmetal_image::{KandinskyImageSrPipeline, LoraSpec, QuantizationMode, VideoUpscaleOptions};

fn upscale_gif_with_lora() -> pmetal_image::Result<()> {
    let lora = LoraSpec::parse("./detail.safetensors:0.75")?;
    let pipe = KandinskyImageSrPipeline::from_dir_with_options(
        Path::new("./Kandinsky-ImageSR-2.0"),
        QuantizationMode::Q8,
        Some(Path::new("./kandinsky-q4_k_m.gguf")),
        &[lora],
    )?;
    let _report = pipe.upscale_gif_file(
        Path::new("anim.gif"),
        Path::new("anim_2x.gif"),
        &VideoUpscaleOptions::default(),
        None,
    )?;
    Ok(())
}
```

### FLUX.1 text-to-image

```rust,no_run
use std::path::Path;
use pmetal_image::{FluxGenerationOptions, FluxPipeline, QuantizationMode};

fn generate_flux() -> pmetal_image::Result<()> {
    let mut pipe = FluxPipeline::from_dir(
        Path::new("./FLUX.1-dev"),
        QuantizationMode::Q8,
        None,
        &[],
    )?;
    let image = pipe.generate(
        "A serene alpine lake at dawn, misty peaks reflected in glass water",
        &FluxGenerationOptions::default(),
    )?;
    image.save("flux.png")?;
    Ok(())
}
```

Use `with_teacache`, `generate_staged` / `img2img_staged`, or `generate_from_embeddings` for step
caching, lower peak RAM, or precomputed embeddings.

## Modules

| Module | Description |
|--------|-------------|
| `pipeline` | `KandinskyImageSrPipeline`, `UpscaleOptions`, `UpscaleReport`, `StageProfile`, `TileProgress` |
| `kandinsky_dit` | `KandinskyImageSrTransformer` 3D DiT and `QuantizationMode` |
| `vae` | `AutoencoderKl` 2D NHWC VAE with tiled encode/decode |
| `scheduler` | `FlowMatchEulerDiscreteScheduler` and `calculate_dynamic_shift` |
| `tiling` | Overlapping tile grids and rolling row-band blending |
| `postprocess` | `BitDepth`, `ColorFix` (`Adain`, `Wavelet`), ICC and JPEG quality handling |
| `video` | Pure-Rust GIF (`upscale_gif_file`) and sanitized `ffmpeg` video (`upscale_video_file`, `probe_video`, `sanitize_ffmpeg_path`, `validate_video_codec`) |
| `lora` | `LoraSpec` and Diffusers/Kohya `DiffusionLora` loading |
| `gguf`, `weights` | GGUF transformer reading and pre-quantized bundle saving/loading |
| `kernels`, `common`, `flow_schedule` | Custom Metal NHWC GroupNorm+SiLU / interleaved 3D RoPE, shared norms/noise/timestep helpers, pure-`std` flow schedule math |
| `flux_dit`, `flux_pipeline`, `text_encoders` | `FluxTransformer2D`, `FluxPipeline`, `FluxStepCache` (TeaCache), `ClipTextModel`, `T5EncoderModel` |
| `error` | `ImageError` and `Result` |

## Requirements

- Rust 1.95 or later
- macOS 14 or later on Apple Silicon
- `ffmpeg` and `ffprobe` on `PATH` for video container upscaling (`upscale_video_file`, `probe_video`)

## License

MIT OR Apache-2.0
