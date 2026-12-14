# pmetal compose

Compose 48 kHz stereo music from text captions and lyrics with `ACE-Music/ACE-Music-V1-Flash` natively on Apple Silicon / MLX.

A typical run takes two steps inside the bundle:

1. The looped LM (`Qwen3-1.7B` looped attention + `Qwen3DSpark` 3-token speculative drafter) plans song metadata (caption, BPM, key/scale, time signature, duration, language), optionally writes an intermediate ABC musical score (unless `--no-abc`), and emits 5 Hz audio-semantic codes.
2. The DiT flow-matching generator (`--sampler midpoint|ab3|euler`, APG + CFG) synthesizes continuous latent audio and decodes it to a 48 kHz stereo 16-bit WAV file.

Models load from the Hub or a local directory (`HF_HOME`, `HF_TOKEN`, `HF_ENDPOINT`, `HF_HUB_OFFLINE`). To serve music generation over HTTP (`POST /v1/audio/music`), pass [`pmetal serve --music-model`](/cli/serve).

## Usage

```bash
pmetal compose [--model <MODEL>] --caption <CAPTION> [--lyrics <LYRICS>] \
  [--output <OUT.wav>] [--duration <SECONDS>] [--max-duration <SECONDS>] \
  [--bpm <BPM>] [--keyscale <KEY>] [--timesignature <N>] [--score <ABC_OR_PATH>] \
  [--no-abc] [--no-music] [--seed <N>] [--precision 4bit|8bit|bf16] \
  [--loop-depth 1|2|3] [--no-drafter] [--sampler midpoint|ab3|euler] \
  [--steps <N>] [--redo 12|16|32] [--cfg-scale <SCALE>] \
  [--full-context] [--fixed-window] [--resident-text-encoders] \
  [--staged] [--decoder-fp32]
```

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `-m`, `--model` | `ACE-Music/ACE-Music-V1-Flash` | Hugging Face repo ID or local ACE-Music bundle directory |
| `-c`, `--caption` | required | Musical style, instrumentation, genre, vocals, and mood description |
| `-l`, `--lyrics` | none | Song lyrics with section tags (e.g. `[Verse] ...`); omit for instrumental |
| `-o`, `--output` | `./music.wav` | Destination 48 kHz stereo 16-bit WAV file |
| `--duration` | none | Target song duration in seconds (`0.08..=600.0`); omit to let the LM choose |
| `--max-duration` | none | Maximum duration ceiling in seconds (`<= 600.0`) |
| `--bpm` | none | Optional tempo override in beats per minute (`0.08..=300.0`) |
| `--keyscale` | none | Optional key and scale override (e.g. `"C major"`, `"F# minor"`) |
| `--timesignature` | none | Optional time signature numerator override (e.g. `"4"`, `"3"`, `"6"`) |
| `--score` | none | Optional ABC score text or path to an `.abc` file (cover mode) |
| `--no-abc` | `false` | Skip intermediate ABC musical score generation in the LM |
| `--no-music` | `false` | Stop after YAML plan and ABC score generation without rendering audio |
| `--seed` | `42` | Random seed for reproducible LM and DiT synthesis |
| `--precision` | `4bit` | Weight precision for the ACE-Music LM and DiT text encoders (`4bit`, `8bit`, `bf16`) |
| `--loop-depth` | none | Looped LM depth (`1`, `2`, or `3`; defaults to bundle `loop/config.json`) |
| `--no-drafter` | `false` | Disable `Qwen3DSpark` speculative decoding in the LM |
| `--sampler` | `midpoint` | Flow-matching ODE solver for the DiT (`midpoint`, `ab3`, `euler`) |
| `--steps` | none | DiT ODE step count (`1..=100`; defaults to solver default) |
| `--redo` | `16` | Overlap crossfade frames per streaming DiT window (`12`, `16`, or `32`) |
| `--cfg-scale` | `1.0` | Guidance scale (`1.0..=20.0`; `1.0` disables unconditional pass) |
| `--full-context` | `false` | Synthesize the full song in one DiT pass instead of streaming 768-frame windows |
| `--fixed-window` | `false` | Pad every streaming DiT window to 768 frames |
| `--resident-text-encoders` | `false` | Keep DiT prompt/lyrics text encoders resident in memory |
| `--staged` | `false` | Unload LM before loading DiT and unload DiT before loading the audio decoder |
| `--decoder-fp32` | `false` | Run the 48 kHz spectral audio decoder in FP32 instead of FP16 |

## Examples

```bash
# Generate an instrumental ambient track with default 4-bit weights
pmetal compose --model ACE-Music/ACE-Music-V1-Flash \
  --caption "warm analog synth pad, gentle piano arpeggios, calm ambient" \
  --duration 30 --output ambient.wav

# Generate a vocal synthwave track with lyrics and explicit tempo/key
pmetal compose --caption "1980s synthwave, gated reverb drums, male vocal" \
  --lyrics "[Verse]\nNeon lights along the bay\n[Chorus]\nDriving till the break of day" \
  --bpm 120 --keyscale "A minor" --sampler ab3 --steps 15 --output synthwave.wav

# Inspect the LM YAML plan and ABC score without running DiT audio synthesis
pmetal compose --caption "baroque harpsichord fugue" --no-music
```
