# pmetal image

Generate or edit images using FLUX.1 (`FLUX.1-schnell` / `FLUX.1-dev`) with native CLIP-L and T5-XXL text encoders on Apple Silicon via MLX.

## Usage

```bash
pmetal image --prompt <PROMPT> --output <FILE>
pmetal image --model black-forest-labs/FLUX.1-schnell --prompt "neon skyline" --output out.png
pmetal image --input init.png --prompt "watercolor painting" --strength 0.65 --output edited.png
```

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `-m`, `--model` | `black-forest-labs/FLUX.1-schnell` | Hugging Face repo ID or local Diffusers/GGUF bundle |
| `-p`, `--prompt` | required | Text prompt describing the generated or edited image |
| `-o`, `--output` | `./output.png` | Destination image path (`.png`, `.jpg`, `.webp`) |
| `-i`, `--input` | none | Optional input image path for image-to-image editing |
| `--strength` | `0.65` | Img2img edit strength in `(0, 1]` |
| `--width` | `1024` | Output width (positive multiple of `16`) |
| `--height` | `1024` | Output height (positive multiple of `16`) |
| `--steps` | `4` | Flow-matching denoising steps |
| `--guidance-scale` | `3.5` | Guidance embedding scale when supported |
| `--seed` | `42` | Deterministic RNG seed |
| `--quant` | `q4` | Weight quantization: `none`, `q8`, `q4`, `mxfp4`, or `nvfp4` |
| `--lora` | none | LoRA adapter `.safetensors` path, optionally suffixed with `:SCALE` (e.g. `style.safetensors:0.8`); repeatable |
| `--transformer-gguf` | none | Optional GGUF transformer file overriding `transformer/*.safetensors` |
