# pmetal-video

Native Apple Silicon video generation on MLX for **Wan2.1 / Wan2.2** (`TI2V-5B`, dual-expert MoE `T2V-A14B` / `I2V-A14B`) and **Lightricks LTX-Video** (`LtxVideoPipeline`, exposed on the CLI as `pmetal video`).

## Supported Families

- **Wan2.1 / Wan2.2** (`WanVideoPipeline`):
  - **UMT5-XXL Text Encoder**: 24-layer bidirectional encoder with relative position attention bias and quantized (`Q4`/`Q8`/`MXFP4`/`NVFP4`) loading.
  - **Causal 3D VAE (`AutoencoderKLWan`)**: Wan2.2 (`z_dim = 48`, `16x16x4`) and Wan2.1 (`z_dim = 16`, `8x8x4`) with causal temporal caching and optional spatial tiling.
  - **3D Patch DiT (`WanTransformer3D`)**: dense `TI2V-5B` and dual-expert `A14B` MoE (`boundary_ratio` high/low-noise switching), GGUF `Q8_0` repacking, `with_vae_dtype`, `with_batch_cfg`, and `VideoEvent` / `VideoStage` callbacks.
  - **Schedulers**: `UniPCMultistepScheduler` (`bh1`/`bh2`) and `FlowMatchEulerDiscreteScheduler`, CFG, first/last-frame I2V conditioning, staged low-memory mode.
- **LTX-Video (`ltx`, `LtxVideoPipeline`)**: T2V and I2V (`is_ltx_video_dir`, `WanVariant::LtxVideo`) using `T5EncoderModel` from `pmetal-image`, `LtxTransformer3D`, full causal 3D `LtxVae3D` (`encode_mode`, `decode_with_tiling`), first-frame I2V clamping, `scheduler/scheduler_config.json` loading, and staged execution.
- **Output formats**: animated GIFs are encoded in pure Rust (`image::codecs::gif::GifEncoder`); MP4 and other video containers pipe frames through `ffmpeg`.

## Installation

```toml
[dependencies]
pmetal-video = "0.13"
```

## Example

```rust,no_run
use pmetal_video::{WanPipelineConfig, WanRequest, WanVideoPipeline};

fn generate() -> pmetal_video::Result<()> {
    let mut pipe = WanVideoPipeline::from_dir(
        "/path/to/Wan2.2-TI2V-5B-Diffusers",
        WanPipelineConfig::default(),
    )?;
    let report = pipe.generate(&WanRequest::new("A sunlit coastal cliffside at golden hour"), None)?;
    println!("Wrote {} frames to {}", report.num_frames, report.output_path.display());
    Ok(())
}
```

## Wan timestep selection

Both UniPC and Euler use the configured static shift unless the checkpoint
enables dynamic shifting. For dynamic schedules, PMetal computes the log
shift from the number of transformer patches across all latent frames. Set
`base_image_seq_len`, `max_image_seq_len`, `base_shift` and `max_shift` in
`scheduler/scheduler_config.json` to the checkpoint's exponential-shift
calibration. The pipeline rejects missing calibration before encoding text.
An explicit `WanPipelineConfig::flow_shift` selects a static shift instead.

## Modules

| Module | Description |
|--------|-------------|
| `pipeline` | `WanVideoPipeline`, `WanPipelineConfig`, `WanRequest`, `VideoEvent`, `VideoStage`, GIF/MP4 export |
| `ltx` | `LtxVideoPipeline`, `LtxTransformer3D`, `LtxVae3D`, `is_ltx_video_dir` |
| `config` | `WanVariant` and model configuration types |
| `umt5`, `transformer`, `vae` | UMT5-XXL encoder, `WanTransformer3D`, and `AutoencoderKLWan` |
| `scheduler`, `unipc_schedule` | `FlowMatchEulerDiscreteScheduler` and `UniPCMultistepScheduler` |
| `error` | `VideoError` and `Result` |

## Requirements

- Rust 1.95 or later
- macOS 14 or later on Apple Silicon
- `ffmpeg` on `PATH` for MP4 / video container output (not required for pure-Rust GIF export)

## License

MIT OR Apache-2.0
