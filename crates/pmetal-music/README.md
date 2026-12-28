# pmetal-music

End-to-end text-to-song music generation on Apple Silicon via MLX, supporting [`ACE-Music/ACE-Music-V1-Flash`](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash).

## Architecture

- **Looped Qwen3.5 LM** (`lm-mlx-4bit`, `lm-mlx-8bit`, `lm`): 24 physical GDN + Full-Attention layers expanded across `depth` (`1`, `2`, or `3`) with `orthoinj` loop boundaries, stage-restricted output heads, and `Qwen3DSpark` speculative decoding with a rank-256 Markov head.
- **3-Stage Composition Protocol**: `plan` (YAML metadata: BPM, key, time signature, duration, language, caption) -> optional `abc` (editable ABC musical score or cover score) -> `music` (25 Hz semantic tokens).
- **Bidirectional Streaming DiT** (`dit/`): dual 24-layer Qwen3.5 text encoders (on-demand or resident), bidirectional 24-layer Qwen3.5 GDN backbone with odd-layer sequence reversal and 6-layer refiner constants, flow-matching ODE solvers (`midpoint`, `ab3`, `euler`) with APG/CFG guidance.
- **48 kHz Stereo Spectral Decoder** (`decoder/`): 1D bottleneck + shared 2D block + L/R 7-stage residual upsampler with phase-split transposed convolutions, fused Metal `SnakeBeta2d` and phase-interleave kernels, and centered Hann-window ISTFT overlap-add.

## Example

```rust,no_run
use pmetal_hub::DownloadOptions;
use pmetal_music::{AceMusicPipeline, MusicPipelineConfig, MusicRequest};

# async fn run() -> pmetal_music::Result<()> {
let mut pipeline = AceMusicPipeline::from_pretrained(
    "ACE-Music/ACE-Music-V1-Flash",
    MusicPipelineConfig::default(),
    &DownloadOptions::default(),
)
.await?;

let request = MusicRequest::new("An upbeat acoustic indie pop song with warm guitar");
let mut on_event = |_event| {};
let report = pipeline.compose(&request, Some(&mut on_event))?;
let wav_bytes = report.to_wav_bytes()?;
std::fs::write("song.wav", wav_bytes)?;
# Ok(())
# }
```
