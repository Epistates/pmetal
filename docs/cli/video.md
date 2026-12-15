# pmetal video

Generate videos locally on Apple Silicon with the **Wan2.2** (and **Wan2.1**) open-weight family (`Wan-AI/Wan2.2-TI2V-5B-Diffusers`, `Wan-AI/Wan2.2-T2V-A14B-Diffusers`, and `Wan-AI/Wan2.2-I2V-A14B-Diffusers`).

## Synopsis

```bash
pmetal video [--model <MODEL>] --prompt <PROMPT> [--output <PATH>] \
  [--image <IMAGE>] [--last-image <IMAGE>] \
  [--width 832] [--height 480] [--num-frames 49] [--fps 24] \
  [--steps 30] [--guidance-scale 5.0] [--guidance-scale-2 <F32>] \
  [--precision q4|q8|bf16|mxfp4|nvfp4] [--scheduler auto|unipc|euler] \
  [--flow-shift <F32>] [--no-staged] [--vae-tiling] [--seed 42]
```

## Supported Variants

- **Wan2.2-TI2V-5B** (`Wan-AI/Wan2.2-TI2V-5B-Diffusers`): Dense 30-layer 5B model supporting both text-to-video and image-to-video (`expand_timesteps = true`), paired with the 48-channel `16x16x4` Wan2.2-VAE.
- **Wan2.2-T2V-A14B / I2V-A14B** (`Wan-AI/Wan2.2-T2V-A14B-Diffusers`, `Wan-AI/Wan2.2-I2V-A14B-Diffusers`): Dual-expert 14B MoE models (`transformer` high-noise + `transformer_2` low-noise switched at `boundary_ratio`) paired with the 16-channel `8x8x4` Wan2.1-VAE.
- **Wan2.1** (`Wan2.1-T2V-*`, `Wan2.1-I2V-*`): Single-expert Diffusers and GGUF checkpoints.

## Options

| Flag | Default | Description |
|------|---------|-------------|
| `-m, --model` | `Wan-AI/Wan2.2-TI2V-5B-Diffusers` | Hugging Face Diffusers repo ID or local bundle directory |
| `-p, --prompt` | required | Positive text prompt describing scene, subject, motion, and lighting |
| `--negative-prompt` | Wan default | Negative prompt for classifier-free guidance (`--guidance-scale > 1.0`) |
| `--image` | none | Optional first-frame conditioning image (`TI2V-5B` / `I2V-A14B`) |
| `--last-image` | none | Optional final-frame conditioning image (`I2V-A14B` / `Wan2.1` interpolation) |
| `-o, --output` | `./video.mp4` | Output video container (`.mp4`, `.mov`, `.mkv`, `.webm`) or `.gif` |
| `--width`, `--height` | `832`, `480` | Frame dimensions (multiples of `32` for TI2V-5B, `16` for A14B) |
| `--num-frames` | `49` | Frame count (`1 + 4k`, e.g. `17`, `49`, `81`) |
| `--fps` | `24.0` | Output frame rate |
| `--steps` | `30` | Denoising steps |
| `--guidance-scale` | `5.0` | Classifier-free guidance scale (`1.0` disables unconditional pass) |
| `--guidance-scale-2` | none | Optional low-noise expert guidance scale for `A14B` MoE models |
| `--precision` | `q4` | On-load quantization for UMT5-XXL and DiT weights (`q4`, `q8`, `bf16`, `mxfp4`, `nvfp4`) |
| `--scheduler` | `auto` | Flow-matching solver (`auto`, `unipc`, `euler`) |
| `--flow-shift` | bundle default | Override flow-matching time shift (`5.0` TI2V-5B, `3.0` A14B) |
| `--no-staged` | `false` | Keep UMT5, transformer(s), and VAE resident instead of staging each stage |
| `--vae-tiling` | `false` | Enable spatial tiled VAE decode to reduce peak memory |
| `--max-sequence-length` | `512` | Maximum UMT5 token sequence length |
| `--seed` | `42` | Deterministic seed for initial latent noise |
| `--video-codec` | `libx264` | FFmpeg codec (`libx264`, `libx265`, `h264_videotoolbox`, `hevc_videotoolbox`, `libvpx-vp9`, `prores_ks`) |
| `--video-crf` | `18` | Container quality CRF (`0..=51`) |

## Examples

```bash
# Text-to-video with Wan2.2-TI2V-5B (staged Q4 by default for Apple Silicon unified memory)
pmetal video \
  --model Wan-AI/Wan2.2-TI2V-5B-Diffusers \
  --prompt "A coastal train gliding past sunlit cliffs at golden hour, cinematic camera pan" \
  --output coastal_train.mp4

# Image-to-video with Wan2.2-TI2V-5B or Wan2.2-I2V-A14B
pmetal video \
  --model Wan-AI/Wan2.2-I2V-A14B-Diffusers \
  --image ./keyframe.png \
  --prompt "Camera slowly pushes in as ocean mist drifts across the rocks" \
  --fps 16 --num-frames 49 --output mist.mp4
```

## See Also

- [pmetal serve](/cli/serve/#video-generation): Serve `POST /v1/videos/generations` with `--video-model`
- [pmetal upscale](/cli/upscale/): Frame-by-frame video/GIF super-resolution with Kandinsky ImageSR 2.0
