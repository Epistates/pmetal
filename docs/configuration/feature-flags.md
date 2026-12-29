# Feature Flags

Cargo feature flags for enabling optional PMetal functionality.

PMetal uses Cargo feature flags to control which crates and capabilities are compiled.

## Feature Matrix

The default set is `cli`, `trainer`, `lora`, `merge` and `ane`. Use `product` for the complete installer including the dashboard, media, distributed, serving and MCP commands. Plugin scaffolding requires `experimental-plugins`.
Entries marked `Yes*` are not listed in `default` but arrive through one of those.

| Feature | Default | Crate | Description |
|---------|---------|-------|-------------|
| `cli` | Yes | — | The `pmetal` binary and its CLI-only dependencies |
| `core` | Yes* | `pmetal-core` | Foundation types, configs, traits |
| `gguf` | Yes* | `pmetal-gguf` | GGUF format support |
| `metal` | Yes* | `pmetal-metal` | Metal GPU kernels |
| `hub` | Yes* | `pmetal-hub` | HuggingFace Hub integration |
| `supervisor` | No | `pmetal-supervisor` | Supervised child job runner, log tailing, and sandboxed tool runner (via `dashboard`) |
| `runtime` | Yes* | `pmetal-runtime` | Tensor runtime: arrays, ops, native engines |
| `cache` | Yes* | `pmetal-cache` | KV caches, prefix reuse, speculative-decoding state |
| `models` | Yes* | `pmetal-models` | LLM architectures |
| `lora` | Yes | `pmetal-lora` | LoRA/QLoRA |
| `trainer` | Yes | `pmetal-trainer` | Training loops (pulls in `data`, `distill`) |
| `data` | Yes* | `pmetal-data` | Dataset loading (via `cli` and `trainer`) |
| `distill` | Yes* | `pmetal-distill` | Knowledge distillation (via `trainer`) |
| `merge` | Yes | `pmetal-merge` | Model merging strategies |
| `distributed` | No | `pmetal-distributed` | Distributed training and `pmetal cluster` |
| `ane` | Yes | — | Apple Neural Engine |
| `dashboard` | No | — | TUI control center |
| `native-only` | **No** | `pmetal-runtime` | Bridge-only build, without `pmetal-cache` or `pmetal-models` |
| `vocoder` | No | `pmetal-vocoder` | BigVGAN neural vocoder |
| `speech` | No | `pmetal-speech` | Text to speech and speech to text (`pmetal speak`, `pmetal transcribe`); with `trainer`, fine-tuning them (`pmetal train-tts`, `pmetal train-asr`) |
| `image` | No | `pmetal-image` | Image, animated GIF, and video super-resolution (`pmetal upscale`, Kandinsky ImageSR 2.0) and FLUX primitives |
| `music` | No | `pmetal-music` | Text-to-song music synthesis (`pmetal compose`, ACE-Music-V1-Flash) |
| `video` | No | `pmetal-video` | Text-to-video and image-to-video generation (`pmetal video`, Wan2.2 / Wan2.1) |
| `serve` | **No** | `pmetal-serve` | Text inference server. Enable media and distributed features separately. |
| `mcp` | **No** | `pmetal-mcp` | MCP server for Claude Desktop (`pmetal mcp`) |
| `product` | **No** | — | Complete release installer (`full`, `dashboard`, `serve`, `mcp`) |
| `experimental-plugins` | **No** | — | Experimental native C-ABI plugin scaffolding (`cli`, `pmetal-runtime/experimental-plugins`) |
| `full` | **No** | — | Every core/ML sub-crate (`core`, `gguf`, `metal`, `hub`, `distributed`, `runtime`, `cache`, `models`, `lora`, `data`, `trainer`, `distill`, `merge`, `vocoder`, `speech`, `image`, `music`, `video`, `ane`; excludes `cli`, `dashboard`, `supervisor`, `serve`, `mcp`, `native-only`, `japanese-word-timings`, `korean-word-timings`) |
| `japanese-word-timings` | **No** | `pmetal-speech` | Word timings for Japanese (`pmetal transcribe --aligner`, and the server's transcription route); embeds the UniDic dictionary (about 190 MB), downloaded when the crate builds. Turns on `speech` |
| `korean-word-timings` | **No** | `pmetal-speech` | Word timings for Korean (`pmetal transcribe --aligner`, and the server's transcription route); embeds the mecab-ko-dic dictionary (about 80 MB), downloaded when the crate builds. Turns on `speech` |

`serve` and `mcp` are opt-in so library consumers don't inherit axum and `turbomcp`. The prebuilt release
binary and the Homebrew formula both enable them, so only a build-it-yourself install needs the
flags.

The word-timing features are opt-in for their size: each embeds a dictionary in the binary. Their
build script downloads it from the Lindera project's site and checks its hash, so the first build
with either needs the network.

## Usage

```bash
# Default features (cli, trainer, lora, merge, ane)
cargo install pmetal

# Complete installer (dashboard, media, distributed, serve, mcp)
cargo install pmetal --features product

# With specific features
cargo install pmetal --features "merge,serve"

# All ML/core sub-crates (no cli/dashboard/serve/mcp)
cargo install pmetal --features full

# Minimal build (no ANE)
cargo build --release --no-default-features --features dashboard
```

## As a Library Dependency

```toml
[dependencies]
pmetal = "0.11"                                    # default features
pmetal = { version = "0.11", features = ["full"] } # every sub-crate

# Minimal library usage without CLI, TUI, or libp2p:
pmetal = { version = "0.11", default-features = false, features = ["hub", "data", "models"] }

# Native-only inference through pmetal-runtime without pmetal-cache or pmetal-models:
pmetal = { version = "0.11", default-features = false, features = ["native-only"] }

# Or depend on the crates you need directly
pmetal-models = "0.11"
pmetal-trainer = "0.11"
pmetal-lora = "0.11"
```

## See Also

- [Installation](/installation/): Build options
- [Advanced SDK Usage](/sdk/advanced/): Crate-level API
