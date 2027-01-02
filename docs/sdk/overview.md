# Rust SDK Overview

How PMetal's 25 workspace crates (plus standalone `pmetal-ffi` and `pmetal-gui`) fit together, how to pick a minimal dependency footprint, and how to work with the public Rust APIs.

## Umbrella Crate vs. Sub-Crates

You can consume PMetal either through the umbrella crate (`pmetal`) or by depending on individual `pmetal-*` crates directly. The Rust examples target the `0.14` release series. The Python extension builds as `pmetal` via `maturin` (`pip install pmetal` when published to PyPI, or `just build-wheel` from source).

**Important for library authors:** `pmetal`'s default features are tailored for `cargo install pmetal` and include the CLI, trainer, merge and ANE features. For library code, set `default-features = false` and enable only the required modules. Select one dependency configuration for each crate.

```toml
[dependencies]
# Inference-only SDK (no CLI, TUI, trainer, or libp2p)
pmetal = { version = "0.14", default-features = false, features = ["hub", "data", "models"] }
```

For training, select the following dependency profile.

```toml
[dependencies]
# Training + LoRA + distillation (no CLI, TUI, or libp2p)
pmetal = { version = "0.14", default-features = false, features = ["hub", "trainer", "ane"] }
```

You can also depend directly on individual components.

```toml
[dependencies]
# Embedded HTTP server with multi-LoRA & Ollama API
pmetal-serve = { version = "0.14", default-features = false }

# Speech synthesis & transcription only
pmetal-speech = "0.14"

# Image, GIF & video super-resolution + FLUX diffusion primitives
pmetal-image = "0.14"

# Job specs & supervised subprocess runner only (no MLX or Metal dependency)
pmetal-core = "0.14"
pmetal-supervisor = "0.14"
```

### Recommended Feature Profiles

| Use Case | Dependency / Features | Pulls in MLX? | Pulls in `libp2p`? |
|----------|-----------------------|---------------|--------------------|
| Job spec validation & CLI launching | `pmetal-core`, `pmetal-supervisor` | No | No |
| Hub search, download & device fit | `pmetal-hub`, `pmetal-metal` | No | No |
| GGUF reading, writing & quantization | `pmetal-gguf` | No | No |
| Text & vision inference | `pmetal` (`default-features = false, features = ["hub", "data", "models"]`) | Yes | No |
| Compiled native inference | `pmetal` (`default-features = false, features = ["native-only"]`) | Yes | No |
| Tokenizer / templates without Arrow/Parquet | `pmetal-data` (`default-features = false, features = ["runtime"]`) | Yes | No |
| Embedded HTTP server (OpenAI/Anthropic/Ollama/Audio) | `pmetal-serve` (`default-features = false` or default with `distributed`) | Yes | Only with `distributed` |
| SFT / LoRA / GRPO / DPO / Distillation | `pmetal` (`default-features = false, features = ["hub", "trainer", "ane"]`) | Yes | No |
| Speech TTS / ASR / Forced Alignment | `pmetal-speech` | Yes | No |
| Image / GIF / Video Super-Resolution & FLUX | `pmetal-image` | Yes | No |
| Model merging & LoRA fusing | `pmetal-merge` | Yes | No |
| Multi-Mac cluster, RDMA/JACCL & placement | `pmetal-distributed` | Only with `mlx-collectives` | Yes |

## Dependency Layering

```text
Layer 0 (Pure Rust / Metal FFI — no MLX):
  pmetal-core-derive -> pmetal-core (incl. fit, capabilities, torch) -> { pmetal-gguf, pmetal-hub, pmetal-metal, pmetal-supervisor }
                                                                         pmetal-distributed (pure Rust by default; optional mlx-collectives / tensor-parallel)

Layer 1 (Tensor Runtime, Native Engines & Caching):
  pmetal-runtime       (MLX/NAX bridge, autodiff, custom Metal kernels, GDN/KDA/BGMV/varlen SDPA)
  pmetal-native-models (5 compiled fast-path native LLM engines over InlineArray)
  pmetal-cache         (KV caches, quantized/TurboQuant fused batch, paged prefix cache, spec state)
  pmetal-data          (tokenizers, chat templates, optional `datasets` Arrow/Parquet, vision/video preprocessing)
  pmetal-vocoder       (BigVGAN vocoder, fused Metal ISTFT, Qwen3-TTS 12 Hz codec, AudioToolbox decoding)

Layer 2 (Models, Adaptation & Engines):
  pmetal-models  (36 architectures, dispatcher, streaming ISQ, speculators, ANE, SSD streaming; no pmetal-hub dep)
  pmetal-lora    (DynamicLoraModel, AdaptedModel, QLoRA incl. MoE experts, DoRA, rsLoRA, PiSSA/OLoRA/LoftQ)
  pmetal-distill (Distiller, TaidDistiller, chunked losses, sharded mmap offline caches)
  pmetal-merge   (19 merge strategies, Hungarian MoE align, f64 streaming LoRA fusion)
  pmetal-speech  (Qwen3Tts, KokoroTts, Qwen3Asr, WhisperAsr, CohereAsr, FishOmniThinker, Qwen3OmniPipeline)
  pmetal-image   (FLUX.1 T2I/img2img, Kandinsky ImageSR 2.0, GIF/ffmpeg video SR)
  pmetal-music   (ACE-Music-V1-Flash pipeline)
  pmetal-video   (Wan2.1/Wan2.2 & LTX-Video pipelines and schedulers)

Layer 3 (Training, Serving & Surfaces):
  pmetal-trainer (orchestrator, TrainingLoop w/ varlen SDPA & compiled steps, GRPO, Preference, KTO, RLKD, continual_guard)
  pmetal-serve   (InferenceEngine, ActiveLoraBatch, quantized FusedBatchKVCache, media routes, /admin, Axum/WS router)
  pmetal-mcp     (MCP stdio server via turbomcp, 68 tools)
  pmetal-py      (PyO3 abi3 + 3.14t Python extension module)
  pmetal-ffi     (Standalone C99 ABI & SwiftPM PMetalKit workspace)
  pmetal         (Umbrella facade, inference_runner / native_inference / distributed_stage, CLI, TUI)
```

## Single Source of Truth: `pmetal-core` Job Specs

Every PMetal workflow (`train`, `grpo`, `serve`, `infer`, `merge`, `quantize`, `speak`, `transcribe`, `upscale`, `train-tts`, `train-asr`, etc.) has a strongly typed spec struct in `pmetal_core::jobs`. Every spec implements `pmetal_core::jobs::Spec` and `pmetal_core::JobFields`:

```rust,no_run
use pmetal_core::jobs::{Spec, TrainSpec};

fn build_validated_spec() -> Result<Vec<String>, Box<dyn std::error::Error>> {
    let mut spec = TrainSpec {
        model: "Qwen/Qwen3-0.6B".into(),
        dataset: "train.jsonl".into(),
        output_dir: "./output".into(),
        lora_r: 16,
        lora_init: "pissa".into(),
        loraplus_lr_ratio: Some(16.0),
        optimizer: "muon".into(),
        lr_schedule: "wsd".into(),
        ..TrainSpec::default()
    };
    spec.normalize().map_err(|errs| format!("{errs:?}"))?;
    Ok(spec.to_argv())
}
```

Use specs directly to validate user configurations, serialize reproducible recipes to JSON/YAML, derive `LoraConfig` / `TrainingConfig`, or launch supervised subprocesses with `pmetal_supervisor::LaunchPlan::for_spec`.

## Runtime Memory & Buffer Cache Management

Since v0.8.0, MLX's freed-buffer cache is bounded by default to 10% of the GPU's recommended working set (preventing unbounded cache growth when sequence lengths vary). SDK callers can inspect or override it explicitly:

```rust,no_run
use pmetal_runtime::memory::{
    buffer_cache_limit, default_buffer_cache_limit, set_buffer_cache_limit,
};

// Keep at most 512 MiB of freed GPU buffers cached for reuse (e.g. multi-model server)
set_buffer_cache_limit(512 * 1024 * 1024);
// Or restore unbounded MLX caching: set_buffer_cache_limit(usize::MAX);
let current = buffer_cache_limit();
let default_bound = default_buffer_cache_limit();
let _ = (current, default_bound);
```

When embedding `pmetal` in a standalone macOS binary, `pmetal_runtime::metallib::locate` discovers `mlx.metallib` from `PMETAL_METALLIB_PATH`, the per-version cache, packaged candidates, or the build directory, in that order. Automatic selection verifies the expected digest when available.

## API Stability & Semver Conventions

Starting in v0.8.0, PMetal follows strict semver-friendly patterns for downstream Rust callers:

1. **`#[non_exhaustive]` outputs, events, and errors**: Enums such as `DynamicModel`, `ModelArchitecture`, `StopReason`, `JobEvent`, `ProcessStatus`, and crate error enums, as well as result/metric structs such as `GenerationOutput`, `StepMetrics`, `EvalMetrics`, and `TrainingInfo`, are `#[non_exhaustive]`.
   - Always include a wildcard `_ => ...` arm when matching on these enums.
   - Always end struct destructuring patterns with `..`.
   - Construct `GenerationOutput` with `GenerationOutput::new(token_ids, num_generated, stop_reason)` and `StepMetrics` / `EvalMetrics` via `Default::default()` + field assignment.
2. **Opaque third-party error sources**: Public error variants wrapping third-party errors (`safetensors`, `serde_json`, `serde_saphyr`, `bitcode`) store `Box<dyn std::error::Error + Send + Sync>` instead of naming the external error type in the signature. Use `std::error::Error::source()` and `.downcast_ref::<serde_json::Error>()` when inspecting causes.
3. **`GenerationOutput::stop_reason` and `load_time`**: Replace `output.stopped_by_token` with `output.stop_reason == StopReason::StopToken`. `output.load_time` separates model load time from TTFT on every engine.
4. **`AppState::llm()` in `pmetal-serve`**: `AppState::engine` is now an optional `ModelSlot` accessed via `state.llm()?`, allowing audio-only servers and non-blocking startup while models load.

## Next Guides

- [Inference & Serving SDK](/sdk/inference-and-serving/)
- [Training & Adaptation SDK](/sdk/training-and-adaptation/)
- [Speech, Distributed & Merging SDK](/sdk/speech-and-distributed/)
- [Advanced SDK Usage](/sdk/advanced/)
