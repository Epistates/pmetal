# Image & Video Super-Resolution Models

PMetal runs **Kandinsky ImageSR 2.0** natively on Apple Silicon via MLX and custom Metal kernels from [`pmetal upscale`](/cli/upscale/), [`pmetal serve --image-model`](/cli/serve/#image-super-resolution), the terminal UI, the desktop app (with an interactive before/after comparison slider), the MCP server (`upscale`), Python (`UpscaleSpec`), and the [`pmetal-image`](https://epistates.github.io/pmetal/pmetal_image/) Rust crate.

## Supported Models

| Model | Layout | Components | Sampling |
|-------|--------|------------|----------|
| `kandinskylab/Kandinsky-ImageSR-2.0` | Baked bundle | 2D FLUX VAE + 3D DiT (`VisualTransformer`) + baked timestep/modulation tables | One-step π-Flow (`x1`, `x2`, `x4`) |
| `kandinskylab/Kandinsky-ImageSR-2.0-Diffusers` | Diffusers bundle | 2D FLUX VAE + continuous `TimestepEmbedder` 3D DiT | One-step π-Flow (`x1`, `x2`, `x4`) |
| `kandinskylab/Kandinsky-ImageSR-2.0-GGUF` | Hybrid Diffusers + GGUF | Auto-detected `Q8_0` (kept natively 8-bit packed) or `Q4`/other GGUF + safetensors VAE | One-step π-Flow (`x1`, `x2`, `x4`) |
| Custom GGUF + LoRA | Any bundle + `--transformer-gguf` / `--lora` | Native packed `Q8_0` (or dequantized + re-quantized) GGUF DiT + fused LoRA deltas | One-step π-Flow |

## Apple Silicon Performance & Quantization

Measured in release mode on Apple Silicon against the local `Kandinsky-ImageSR-2.0` snapshot (`1920x1080` poster at `x1`, `creativity=4`, and `1024x1024` parity test vs input):

| Configuration | Active MLX Memory | Model Load | Inference Time | PSNR vs Input |
|---------------|------------------:|-----------:|---------------:|--------------:|
| BF16 (`--quant none`, 1080p / 6 tiles) | 7763.5 MiB | 20.92 s | 31.85 s (Tile 1 `7.52 s`, Tiles 2–6 `4.45–5.11 s`) | 31.12 dB (1024×1024) |
| Diffusers BF16 (1024×1024 / 1 tile) | 7763.5 MiB | — | 7.20 s | 31.12 dB |
| Q8 (`--quant q8`, 1024×1024 / 1 tile) | 4249.4 MiB | 63.02 s (cold quantize) | 7.31 s | 31.12 dB |
| Native packed GGUF `Q8_0` (`Kandinsky-ImageSR-2.0-GGUF`, 256×256 → 1024×1024) | 4482.2 MiB | 30.97 s | 11.27 s (`dit=6.84–7.60 s`) | Native 8-bit |
| Pre-quantized Q8 bundle (`--save-quantized` warm reload) | 4249.4 MiB | **0.54 s** | 5.93 s (`256x256`) | Bit-identical to cold Q8 |
| MXFP4 (`--quant mxfp4`, 256×256) | **2256.4 MiB** | 16.57 s | 4.69 s | — |

Key runtime optimizations built into `pmetal-image`:
- **Shapeless compiled ops** in `pmetal-runtime` (`fused_gelu_erf`, `fused_adaln_modulate`, `fused_gated_residual`).
- **Custom Metal kernels** (`group_norm_nhwc` with fused SiLU and interleaved 3D `rope_3d_interleaved_bhnd`).
- **F32 precision guardrails** for QK-norm, 3D RoPE, and the DiT residual stream (preventing BF16 drift across deep blocks).
- **`async_eval` CPU/GPU double-buffering** overlapping next-tile preparation with GPU execution, plus rolling row-band blending (`0.03 s` total host CPU overhead at 1080p) and cached boundary windows.

## Recursive Multi-Pass Upscaling

Pass `--recursive N` (`--passes N`) to feed the output of pass `k` back into pass `k+1` (for example `--upscale-factor 2 --recursive 2` yields 4× magnification, or `--upscale-factor 4 --recursive 2` yields 16×):
- Intermediate passes execute unresized in 16-bit precision (`BitDepth::Bits16`) so 8-bit quantization banding never compounds between iterations.
- Target dimensions (`--target-width` / `--target-height`) and the requested `--bit-depth` apply on the final pass.
- Note that recursive passes compound diffusion regeneration per pass, whereas `--upscale-factor 4 --recursive 1` runs a single direct 4× pass trained for pixel faithfulness.

## Video & Animated GIF Upscaling

When given an animated `.gif` or a video file (`.mp4`, `.mov`, `.mkv`, `.webm`, `.avi`, `.m4v`, `.ts`, `.flv`), `pmetal upscale` decodes frames sequentially, runs the loaded `KandinskyImageSrPipeline` once per frame (clearing the MLX cache cleanly between frames), and streams the output straight back into a GIF or an `ffmpeg` pipe:
- **Animated GIFs**: pure Rust decoding/encoding preserving per-frame timing delays and RGBA alpha transparency (or converting directly into MP4/MOV/MKV).
- **Video containers**: `ffprobe` inspection + streaming `ffmpeg` `rawvideo rgb24` decode/encode pipes with original audio passthrough (`-c:a copy`), hardware-accelerated VideoToolbox (`h264_videotoolbox`, `hevc_videotoolbox`) or software (`libx264`, `libx265`, `libvpx-vp9`, `prores_ks`) codecs, `--fps`, and `--max-frames`.
- **Temporal tone consistency**: since ImageSR 2.0 denoises frames independently, pairing video/GIF runs with `--color-fix wavelet` or `--color-fix adain` anchors low-frequency brightness and color palette to the bicubic source frame to reduce frame-to-frame flicker.

## Kandinsky ImageSR 2.0 vs. Kandinsky 6.0 Video SR (`kandinsky-video-sr`)

PMetal targets **Kandinsky ImageSR 2.0** (the 2D spatial model designed for images and frame-wise workflows) rather than **Kandinsky 6.0 Video SR** (`kandinsky-video-sr`). Their architectures differ substantially:

| Aspect | Kandinsky ImageSR 2.0 (`pmetal-image`) | Kandinsky 6.0 Video SR (`kandinsky-video-sr`) |
|---|---|---|
| **Domain & Model Size** | Spatial image SR (`Kandinsky-ImageSR-2.0`); ~7.76 GiB active BF16 / **4.25 GiB Q8** / **2.26 GiB MXFP4** on Apple Silicon | 3D spatio-temporal clip SR (`Kandinsky-6.0-VSR-2.0`, 12.75 GiB GPU weights BF16 / 8.87 GiB GGUF Q8_0; **21.9–25.8 GiB peak VRAM** on H100) |
| **VAE Architecture** | Standard **2D FLUX AutoencoderKL** (`(1, H, W, C)` NHWC, ×8 spatial factor); encodes upscaled pixel tiles | **3D Video KVAE** (`KVAE-3D-2.0-t4s16`, ×16 spatial, ×4 temporal factor) requiring temporal causal convolutions & split/Context-Parallel KVAE decode |
| **Upscaling Flow** | Upscale tile in pixel space first (`bicubic`) → VAE encode → 1-step DiT denoise → VAE decode | Encode LR video once → **learned Latent Upscaler** (`x2`/`x4` 3D conv/attention net in latent space) → 2–4 step DiT denoise → KVAE decode |
| **Temporal Modeling** | Frame-by-frame (`upscale_gif_file` / `upscale_video_file` with optional `--color-fix` color anchoring); zero clip-length cap | Joint 3D temporal attention with `NABLA` sparse block attention (`flex` / CUDA `cutedsl` SM90), trained at 24 fps / 121 frames, capped at 361 frames (15 s) |
| **Upscale Factors** | `x1` (enhancement), `x2`, `x4`, arbitrary aspect resize, plus arbitrary `--recursive` passes | `x2`, `x4`, `x2.25` (pixel x1.125 + latent x2), and `hd`/`fullhd`/`2k` delivery buckets |
| **Runtime & Hardware** | Native Rust + MLX + custom Metal kernels on Apple Silicon Unified Memory | Python + PyTorch + CUDA SM90 (`flash-attn-4` / `torch.compile` / MagiCompiler) |

Because `kandinsky-video-sr` relies on the temporal 3D Video KVAE, learned latent upscaler bank, and sparse CUDA `NABLA` kernels across whole 5–15 s clips, PMetal supports video clips today by streaming frames through the fast 1-step ImageSR 2.0 model on Apple Silicon without arbitrary 15-second clip caps or CUDA dependencies.

## FLUX.1 Image Generation (`pmetal image`)

`pmetal-image` ships full end-to-end **FLUX.1** text-to-image and img2img generation via [`pmetal image`](/cli/image/), `POST /v1/images/generations`, and `POST /v1/images/edits`:
- [`ClipTextModel` and `T5EncoderModel`](https://epistates.github.io/pmetal/pmetal_image/text_encoders/) (with staged encoder unloading)
- [`FlowMatchEulerDiscreteScheduler`](https://epistates.github.io/pmetal/pmetal_image/scheduler/struct.FlowMatchEulerDiscreteScheduler.html) (static and dynamic logit-normal time shifting)
- [`FluxTransformer2D`](https://epistates.github.io/pmetal/pmetal_image/flux_dit/struct.FluxTransformer2D.html) (double-stream + single-stream DiT blocks, GGUF/FP8/LoRA, `Q8`/`Q4`/`MXFP4`/`NVFP4`)
- [`FluxPipeline`](https://epistates.github.io/pmetal/pmetal_image/flux_pipeline/struct.FluxPipeline.html) (end-to-end T2I/img2img, `generate_from_embeddings`, **TeaCache** `with_teacache` / `FluxStepCache`, and tiled VAE decode)

For generative video (**Wan2.1 / Wan2.2** and **LTX-Video**, distinct from frame-wise ImageSR upscaling), see [`pmetal video`](/cli/video/) and `POST /v1/videos/generations`.

## See Also

- [`pmetal image`](/cli/image/): FLUX.1 T2I/img2img CLI reference
- [`pmetal video`](/cli/video/): Wan2.1/2.2 & LTX-Video generation CLI reference
- [`pmetal upscale`](/cli/upscale/): full CLI flags and video/GIF/recursive examples
- [`pmetal serve`](/cli/serve/#image-super-resolution): `POST /v1/images/upscale`, `/v1/images/generations`, and `/v1/images/edits`
