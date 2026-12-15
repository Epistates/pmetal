# `pmetal-video`

Native Apple Silicon video generation on MLX for the **Wan2.2** open-weight family (`Wan-AI/Wan2.2-TI2V-5B-Diffusers`, `Wan-AI/Wan2.2-T2V-A14B-Diffusers`, and `Wan-AI/Wan2.2-I2V-A14B-Diffusers`).

## Components

1. **UMT5-XXL Text Encoder**: 24-layer bidirectional encoder with per-layer relative position attention bias and quantized (`Q4`/`Q8`/`MXFP4`/`NVFP4`) weight loading.
2. **Causal 3D VAE (`AutoencoderKLWan`)**: Supports both **Wan2.2-VAE** (`z_dim = 48`, `16x16x4` compression, residual up/down blocks) and **Wan2.1-VAE** (`z_dim = 16`, `8x8x4` compression) with causal temporal frame caching and optional spatial tiling.
3. **3D Patch Diffusion Transformer (`WanTransformer3D`)**: Supports dense `TI2V-5B` (`expand_timesteps`, 48 latent channels) and dual-expert `A14B` MoE (`boundary_ratio` sequential high/low-noise expert switching), GGUF `Q8_0` repacking, and quantized weights.
4. **Schedulers & Video Pipeline**: Flow-matching `UniPCMultistepScheduler` (`bh1`/`bh2`, `flow_shift`) and `FlowMatchEulerDiscreteScheduler`, classifier-free guidance, first/last frame I2V conditioning, staged low-memory execution, and MP4/GIF output via `ffmpeg`.

```rust,no_run
use pmetal_video::{WanPipelineConfig, WanRequest, WanVideoPipeline};

let mut pipe = WanVideoPipeline::from_dir("/path/to/Wan2.2-TI2V-5B-Diffusers", WanPipelineConfig::default())?;
let report = pipe.generate(&WanRequest::new("A sunlit coastal cliffside at golden hour"), None)?;
println!("Wrote {} frames to {}", report.num_frames, report.output_path.display());
# Ok::<(), pmetal_video::VideoError>(())
```
