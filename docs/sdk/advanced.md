# Advanced SDK Usage

Lower-level crate APIs for full control over training loops, models, and pipelines.

The `pmetal` crate re-exports every sub-crate, so `use pmetal::prelude::*;` is usually all you
need. Each sub-crate is also publishable on its own if you want a narrower dependency tree.

## Architecture

PMetal is a Rust workspace of **25 crates**, plus standalone workspaces `pmetal-gui` (desktop app) and `pmetal-ffi` (C99 ABI & SwiftPM `PMetalKit`):

| Crate | Purpose |
|-------|---------|
| `pmetal` | CLI binary, TUI, inference runner, `distributed_stage`, and umbrella library |
| `pmetal-core` | Foundation: configs, traits, `fit`, `capabilities`, restricted `torch` reader, job specs |
| `pmetal-core-derive` | Derive macros for `JobSpec` and `ConfigBuilder` |
| `pmetal-runtime` | Tensor runtime: arrays, autodiff, MLX/NAX JIT, optimizers, custom Metal kernels |
| `pmetal-native-models` | 5 compiled fast-path native LLM engines over `InlineArray` |
| `pmetal-metal` | Metal 3/4/4.1 context, NAX quant matmul, `Metal4CommandContext`/`MTL4CounterHeap`, ANE `SplitArgmaxHead` & f16 co-execution |
| `pmetal-cache` | KV caches (incl. quantized/TurboQuant `FusedBatchKVCache`), paged prefix cache, spec state |
| `pmetal-models` | 36 architectures (20 MoE-offloadable), streaming ISQ, PP/TP, speculators; no `pmetal-hub` dep |
| `pmetal-lora` | LoRA/QLoRA (incl. MoE experts)/DoRA/rsLoRA/PiSSA/LoRA+ (`AdaptedModel`, `DynamicLoraModel`) |
| `pmetal-trainer` | Training loops (varlen SDPA, Level 1/2 compiled steps, GRPO, RLKD, `continual_guard`, streamed LoRA) |
| `pmetal-data` | Dataset loading (optional `datasets` feature), chat templates, tokenizers, vision/video preprocessing |
| `pmetal-hub` | Hugging Face Hub client and atomic artifact transactions (`fit`/`torch` re-exported from `pmetal-core`) |
| `pmetal-distill` | Knowledge distillation (losses, chunked KL/JSD/TAID, sharded mmap offline caches) |
| `pmetal-merge` | Model merging (19 strategies), Hungarian MoE alignment, f64 LoRA fusing |
| `pmetal-gguf` | GGUF reader, writer, NEON dequant, imatrix, and 33 quantization methods (incl. IQ1–IQ3) |
| `pmetal-distributed` | Distributed training, TB5 RDMA/JACCL, `tensor_parallel::plan`, hybrid PP+TP, disaggregated KV |
| `pmetal-vocoder` | BigVGAN neural vocoder, fused Metal ISTFT, & Qwen3-TTS 12 Hz codec |
| `pmetal-speech` | Qwen3-TTS/ASR/Omni, Kokoro-82M, Whisper, Cohere Transcribe 2.0, Fish Omni, and fine-tuning |
| `pmetal-image` | FLUX.1 T2I/img2img, Kandinsky ImageSR 2.0, and GIF/video super-resolution |
| `pmetal-music` | ACE-Music-V1-Flash text-to-song pipeline |
| `pmetal-video` | Wan2.1/Wan2.2 & LTX-Video generation and scheduling |
| `pmetal-serve` | OpenAI-, Anthropic-, Ollama-, and Media-compatible HTTP/WS server, batched multi-LoRA, `/admin` |
| `pmetal-supervisor` | Supervised `pmetal` child processes, orphan recovery, and Seatbelt sandbox |
| `pmetal-mcp` | MCP server for Claude Desktop and other MCP clients (68 tools) |
| `pmetal-py` | Python bindings (maturin/PyO3 `abi3` + 3.14t) |
| `pmetal-ffi` *(standalone)* | Versioned C99 ABI & SwiftPM bridge (`PMetalKit`) |

## Model Loading

Note that `pmetal::prelude::*` brings in `pmetal_core::Result<T>`, a one-parameter alias. Spell `std::result::Result<T, E>` when calling functions that return another error type, such as `DynamicModel::load` (`Exception`).

`DynamicModel::load` detects the architecture from `config.json` and dispatches to the right
implementation. It is synchronous and takes a **local directory**; resolve HuggingFace ids first
with `pmetal_hub::resolve_model_path`.

```rust
use pmetal::prelude::*;

// Local directory
let model = DynamicModel::load("./my-model/")?;

// HuggingFace id: download (or reuse the cache), then load
let model_dir = pmetal::hub::resolve_model_path("Qwen/Qwen3-0.6B", None, None).await?;
let model = DynamicModel::load(&model_dir)?;
```

For LoRA training, load through `DynamicLoraModel::from_pretrained`, which attaches adapters to the same model the dispatcher loads:

```rust
let lora_config = pmetal::core::LoraConfig::builder().r(16).alpha(32.0).build();
let model = DynamicLoraModel::from_pretrained(&model_dir, lora_config.clone())?;
```

## Manual Training Loop

`TrainingLoop::new` takes a single `TrainingLoopConfig` and returns an error for a configuration
that cannot work; the model and dataset are passed to `run`, which packs sequences when
`use_sequence_packing` is set. For a complete working program, see
[`finetune_manual.rs`](https://github.com/Epistates/pmetal/blob/main/crates/pmetal/examples/finetune_manual.rs).

```rust
use pmetal::prelude::*;

let tokenizer = Tokenizer::from_model_dir(&model_dir)?;
let chat_template = pmetal::data::chat_templates::detect_chat_template(
    &model_dir,
    &model_dir.to_string_lossy(),
);

let dataset = TrainingDataset::from_jsonl_tokenized(
    "train.jsonl",
    &tokenizer,
    DatasetFormat::Auto,
    2048,
    Some(&chat_template),
    None,
)?;

let loop_config = TrainingLoopConfig::builder()
    .training(
        pmetal::core::TrainingConfig::builder()
            .learning_rate(2e-4)
            .batch_size(1)
            .num_epochs(3)
            .max_seq_len(2048)
            .output_dir("./output")
            .build(),
    )
    .dataloader(
        DataLoaderConfig::builder()
            .batch_size(1)
            .max_seq_len(2048)
            .pad_token_id(tokenizer.pad_token_id().unwrap_or(0))
            .build(),
    )
    .use_sequence_packing(true)
    .build();

let checkpoints = CheckpointManager::new("./output/checkpoints")?.with_max_checkpoints(3);

let mut training_loop = TrainingLoop::new(loop_config)?;
training_loop.add_callback(Box::new(LoggingCallback::new(10)));

let mut model = model;
training_loop.run(&mut model, dataset, None, Some(&checkpoints))?;

// A PEFT adapter directory: adapter_model.safetensors and adapter_config.json
let weights = pmetal::trainer::orchestrator::save_adapter(
    &model,
    std::path::Path::new("./output"),
    &lora_config,
    Some(&model_dir.to_string_lossy()),
)?;

println!("final loss {:.4} over {} steps, adapter at {}",
    training_loop.current_loss(), training_loop.current_step(), weights.display());
```

## Callback System

`TrainingCallback` lives in `pmetal-core` and is re-exported from the prelude. Every method has a
default, so implement only the hooks you need.

```rust
use pmetal::prelude::TrainingCallback;

struct MyCallback;

impl TrainingCallback for MyCallback {
    fn on_step_start(&mut self, _step: usize) { /* ... */ }
    fn on_step_end(&mut self, _step: usize, _loss: f64) { /* ... */ }
    fn should_stop(&self) -> bool { false }
}

training_loop.add_callback(Box::new(MyCallback));
```

`on_step_end_with_metrics` gives the same hook plus timing, throughput and learning rate; its
default implementation forwards to `on_step_end`. `ProgressCallback`, `LoggingCallback` and
`MetricsJsonCallback` are provided out of the box.

## See Also

- [SDK Overview](/sdk/overview/): Crate dependency map, minimal feature profiles, and 0.8.0 API stability (`#[non_exhaustive]`)
- [Inference & Serving SDK](/sdk/inference-and-serving/): `InferenceRunner`, `DynamicModel`, ANE `WeightFormat`, embedded `pmetal-serve`, multi-LoRA, and `pmetal-supervisor`
- [Training & Adaptation SDK](/sdk/training-and-adaptation/): SFT, LoRA/DoRA/PiSSA/LoRA+, GRPO/DAPO/GSPO, Preference/KTO, Distillation, RLKD, and custom callbacks
- [Speech & Distributed SDK](/sdk/speech-and-distributed/): Qwen3-TTS/ASR/Aligner, speech fine-tuning, TB5 RDMA/JACCL, cluster planning, and model merging
- [`crates/pmetal/examples/`](https://github.com/Epistates/pmetal/tree/main/crates/pmetal/examples/): complete working examples, including `finetune_manual.rs`, which this page mirrors
- [Python SDK](/python/full-control/): the same pipeline from Python
