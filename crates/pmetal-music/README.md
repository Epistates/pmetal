# pmetal-music

Run the [ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) generation pipeline on Apple Silicon with MLX. The crate implements the planning, score, and synthesis stages behind `pmetal compose`.

## Architecture

- **Looped Qwen3.5 LM** (`lm`): 24 physical GDN + Full-Attention layers expanded across `depth` (`1`, `2`, or `3`) with `orthoinj` loop boundaries, stage-restricted output heads, `MusicPrecision` (`Mlx4Bit`, `Mlx8Bit`, `Bf16`), and `Qwen3DSpark` speculative decoding with a rank-256 Markov head.
- **3-Stage Composition Protocol**: `plan` (YAML metadata: BPM, key, time signature, duration, language, caption) -> optional `abc` (editable ABC musical score or cover score) -> `music` (25 Hz semantic tokens).
- **Bidirectional Streaming DiT** (`dit`): dual 24-layer Qwen3.5 text encoders (resident or staged), bidirectional 24-layer Qwen3.5 GDN backbone with odd-layer sequence reversal and a 6-layer refiner (`layers.18..=23`), flow-matching ODE solvers (`midpoint`, `ab3`, `euler`) with APG/CFG guidance, and 768-frame overlapping crossfade windows (`MusicTimeline`).
- **48 kHz Stereo Spectral Decoder** (`decoder`): 1D bottleneck + shared 2D block + L/R 7-stage residual upsampler with phase-split transposed convolutions, fused Metal `SnakeBeta2d` / phase-interleave kernels, and centered Hann-window ISTFT overlap-add delegated to `pmetal-vocoder`'s fused Metal kernel (`hop = 480`, chunked at 128 frames / 32 overlap).

## Installation

```toml
[dependencies]
pmetal-music = "0.14"
```

## Example

```rust,no_run
use pmetal_hub::DownloadOptions;
use pmetal_music::{AceMusicPipeline, MusicPipelineConfig, MusicRequest};

async fn compose_song() -> pmetal_music::Result<()> {
    // Use `AceMusicPipeline::from_dir` for an offline/local bundle.
    let mut pipeline = AceMusicPipeline::from_pretrained(
        "ACE-Music/ACE-Music-V1-Flash",
        MusicPipelineConfig::default(), // enable `staged` for lower peak RAM
        &DownloadOptions::default(),
    )
    .await?;

    let request = MusicRequest::new("An upbeat acoustic indie pop song with warm guitar");
    let mut on_event = |_event| {}; // receives `MusicEvent` stage progress
    let report = pipeline.compose(&request, Some(&mut on_event))?;
    report.write_wav("song.wav")?;
    Ok(())
}
```

## Modules

| Module | Description |
|--------|-------------|
| `pipeline` | `AceMusicPipeline` (`from_pretrained`, `from_dir`, `compose`), `MusicPipelineConfig`, `MusicRequest`, `MusicEvent`, `MusicReport` |
| `config`, `contract` | `MusicPrecision`, model configs, and composition protocol contracts |
| `lm`, `sampling` | Looped Qwen3.5 LM, `Qwen3DSpark` drafter, and token sampling |
| `dit`, `timeline`, `window_plan` | Bidirectional GDN streaming DiT, `DitSamplerKind`, and 768-frame overlapping crossfade `MusicTimeline` |
| `decoder` | 48 kHz stereo spectral decoder backed by `pmetal-vocoder` fused Metal ISTFT |
| `error` | `MusicError` and `Result` |

## Requirements

- Rust 1.95 or later
- macOS 14 or later on Apple Silicon

## License

MIT OR Apache-2.0
