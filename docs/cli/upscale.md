# pmetal upscale

Super-resolve and enhance images, animated GIFs, video files, and directories with Kandinsky ImageSR 2.0 natively on the Apple Silicon GPU via MLX.

Models load from the Hugging Face Hub (including local `HF_HOME` snapshots) or a local directory (`Kandinsky-ImageSR-2.0` baked bundles, `Kandinsky-ImageSR-2.0-Diffusers`, and hybrid `Kandinsky-ImageSR-2.0-GGUF` bundles). Safetensors vs. `.gguf` transformer weights are auto-detected inside bundles, and passing a `.gguf` file inside a bundle as `--model` or `--transformer-gguf` infers the sibling `model_index.json` + VAE automatically. To keep a model hot across HTTP requests, run [`pmetal serve --image-model`](/cli/serve/#image-super-resolution) instead.

## Usage

```bash
pmetal upscale --model <MODEL> --input <IN> --output <OUT> \
  [--upscale-factor 1|2|4] [--recursive <N>] \
  [--creativity 0..=8 | --one-step-t <T>] [--overlap <F>] \
  [--quant none|q8|q4|mxfp4|nvfp4] [--color-fix none|adain|wavelet] \
  [--bit-depth 8|16] [--quality 1..=100] \
  [--target-width <W>] [--target-height <H>] \
  [--staged] [--vae-tiling [--vae-tile-size <PX>]] \
  [--lora <PATH[:SCALE]>...] [--transformer-gguf <FILE.gguf>] \
  [--save-quantized <BUNDLE_DIR>] [--profile] \
  [--video-codec <CODEC>] [--video-crf <CRF>] [--fps <FPS>] \
  [--max-frames <N>] [--no-audio]
```

## Input & Output Modes

`--input` and `--output` dispatch automatically by file type:

- **Single image** (`.png`, `.jpg`, `.jpeg`, `.webp`, `.tif`, `.tiff`, `.bmp`): preserves EXIF orientation, ICC color profiles, RGBA transparency, and optional 16-bit depth (`PNG`/`TIFF`).
- **Animated GIF** (`.gif`): decodes frames with pure Rust (preserving per-frame delays and RGBA transparency), upscales every frame sequentially while keeping the loaded model hot on GPU, and writes either an animated `.gif` or an `ffmpeg` video file.
- **Video container** (`.mp4`, `.mov`, `.mkv`, `.webm`, `.avi`, `.m4v`, `.ts`, `.flv`): streams decoded `rgb24` frames from `ffmpeg`, upscales each frame in sequence, streams output frames directly to an `ffmpeg` encoder (without writing raw frame dumps to disk), and copies the source audio track unless `--no-audio` is set. Requires `ffmpeg` and `ffprobe` on `PATH` (for example `brew install ffmpeg`).
- **Batch directory**: passing a directory as `--input` loads the model once and processes every supported image, GIF, and video file inside into the `--output` directory.

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `-m`, `--model` | `kandinskylab/Kandinsky-ImageSR-2.0` | Hugging Face repo ID (`Kandinsky-ImageSR-2.0`, `-Diffusers`, `-GGUF`), local bundle dir, or `.gguf` file inside a bundle |
| `-i`, `--input` | required | Input image, GIF, video file, or directory of media files |
| `-o`, `--output` | required | Output image, GIF, video file, or output directory (for directory inputs) |
| `--upscale-factor` | `4` | Spatial upscale factor per pass: `1` (native enhancement), `2`, or `4` |
| `--recursive` | `1` | Number of recursive passes feeding output back into input (`1..=16`; e.g. `--upscale-factor 2 --recursive 2` gives 4× total). Alias: `--passes` |
| `--creativity` | model default | Calibrated creativity preset `0..=8` (mutually exclusive with `--one-step-t`) |
| `--one-step-t` | model default | Explicit one-step flow timestep strictly in `(0, 1)` (mutually exclusive with `--creativity`) |
| `--overlap` | `0.25` | Fractional low-resolution overlap between adjacent tiles in `[0, 1)` |
| `--quant` | `none` | Transformer block quantization at load: `none` (BF16), `q8`, `q4`, `mxfp4`, or `nvfp4` |
| `--color-fix` | `none` | Post-upscale tone matching against the bicubic reference: `none`, `adain`, or `wavelet` |
| `--bit-depth` | `8` | Output bit depth per channel (`8` or `16` for PNG/TIFF). Intermediate `--recursive` passes always stay 16-bit |
| `--quality` | `92` | JPEG encoder quality (`1..=100`) |
| `--target-width` | none | Exact output width via Lanczos3 resample; preserves aspect ratio when `--target-height` is omitted |
| `--target-height` | none | Exact output height via Lanczos3 resample; preserves aspect ratio when `--target-width` is omitted |
| `--staged` | `false` | Run all tiles through VAE encode -> 3D DiT -> VAE decode in stages to reduce peak memory |
| `--vae-tiling` | `false` | Tile VAE encode/decode inside each pixel tile to bound peak activation memory |
| `--vae-tile-size` | `512` | Pixel tile size when `--vae-tiling` is enabled (`64..=4096`) |
| `--lora` | none | LoRA `.safetensors` path (Diffusers or Kohya), optionally suffixed with `:SCALE` (repeatable) |
| `--transformer-gguf` | none | Explicit `.gguf` transformer file (auto-infers sibling `model_index.json` bundle when `--model` is omitted) |
| `--save-quantized` | none | Export loaded (and quantized/LoRA-merged) weights to a directory for ~0.5 s warm reloads |
| `--profile` | `false` | Synchronize GPU stages and print `load`, `vae_encode`, `dit`, `vae_decode`, `cpu`, and `peak_mlx` breakdown |
| `--video-codec` | `libx264` | Video encoder passed to `ffmpeg -c:v`: `libx264`, `libx265`, `h264_videotoolbox`, `hevc_videotoolbox`, `libvpx-vp9`, `prores_ks` |
| `--video-crf` | `18` | Video CRF (`0..=51`; lower is higher quality, mapped to `-q:v` for VideoToolbox codecs) |
| `--fps` | source FPS | Override output frame rate for GIF or video inputs |
| `--max-frames` | none | Cap the number of frames processed for GIF or video inputs |
| `--no-audio` | `false` | Strip the source audio track when writing video output |

## Examples

```bash
# Load a hybrid Diffusers+GGUF snapshot straight from HF_HOME (auto-detects Q8_0 GGUF, stays 8-bit)
pmetal upscale --model kandinskylab/Kandinsky-ImageSR-2.0-GGUF \
  --input photo.png --output photo_4x.png

# Or point directly at a .gguf file inside a snapshot (infers sibling VAE/config)
pmetal upscale --model /path/to/Kandinsky-ImageSR-2.0-x1-Q8_0.gguf \
  --input photo.png --output photo_4x.png

# Native 4x super-resolution on a photo
pmetal upscale --input photo.png --output photo_4x.png

# Save an 8-bit pre-quantized bundle once, then reload in ~0.5 s for subsequent runs
pmetal upscale --input photo.png --output photo_q8.png --quant q8 --save-quantized ./kandinsky-q8
pmetal upscale --model ./kandinsky-q8 --input photo.png --output photo_q8_fast.png --color-fix wavelet

# Two recursive 2x passes (4x total) with intermediate 16-bit precision
pmetal upscale --model ./kandinsky-q8 --input sprite.png --output sprite_4x.png \
  --upscale-factor 2 --recursive 2 --creativity 3

# MXFP4 low-memory mode (~2.3 GiB active GPU memory) with stage profiling
pmetal upscale --input poster.png --output poster_2x.png \
  --upscale-factor 2 --quant mxfp4 --color-fix adain --profile

# Upscale an animated GIF (preserves alpha & frame delays) or convert it to MP4
pmetal upscale --model ./kandinsky-q8 --input clip.gif --output clip_2x.gif --upscale-factor 2
pmetal upscale --model ./kandinsky-q8 --input clip.gif --output clip_2x.mp4 --upscale-factor 2 --fps 24

# Upscale an MP4 video with hardware HEVC encoding, keeping original audio
pmetal upscale --model ./kandinsky-q8 --input clip.mp4 --output clip_2x.mp4 \
  --upscale-factor 2 --color-fix wavelet --video-codec hevc_videotoolbox --video-crf 20

# Batch upscale a directory of images, GIFs, and videos with a LoRA adapter
pmetal upscale --model ./kandinsky-q8 --lora ./detail.safetensors:0.8 \
  --input ./frames_in --output ./frames_out --upscale-factor 2
```

See [Image & Video Models](/models/image/) for benchmarks, quantization trade-offs, and how `Kandinsky-ImageSR-2.0` compares with Kandinsky 6.0 Video SR.
