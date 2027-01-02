# pmetal (Python)

Run training and inference from Python on Apple Silicon. The native extension shares job definitions, defaults, and validation with the PMetal CLI.

- macOS 14 or later, Apple Silicon (arm64) only. CPython 3.11–3.15 (`abi3` wheel for standard GIL builds) plus a dedicated free-threaded CPython 3.14t wheel (`cp314-cp314t-macosx_14_0_arm64`, `PYTHON_GIL=0`).
- Fully typed (`py.typed`, stubs checked with mypy and pyright in strict mode).
- Long calls (training, generation, downloads) release the GIL, stop cleanly on
  Ctrl-C, and report failures as typed exceptions.

## Install

When released on PyPI:

```bash
pip install pmetal
```

Or build from a checkout with [maturin](https://www.maturin.rs):

```bash
cd crates/pmetal-py
pip install maturin
maturin develop --profile wheel
```

### Model and trainer interfaces

```python
from pmetal import FastLanguageModel, FastVisionModel, SFTConfig, SFTTrainer
```

Use `FastLanguageModel`, `FastVisionModel`, or `FastModel` to load a checkpoint. Pass a local dataset path, a `list[dict]`, or a Hugging Face `Dataset` to `SFTTrainer` or `GRPOTrainer`.

`just build-wheel` builds a wheel into `target/wheels/` bundling `pmetal`,
`mlx.metallib`, and one shared relocatable `libpmetal_mlx.dylib` (see
[Building a wheel](#building-a-wheel) for release CI vs local builds and why
the `wheel` profile is used instead of `--release`).

## The job specs

31 `pmetal` subcommands expose typed spec classes: `TrainSpec`, `GrpoSpec`,
`PreferenceSpec`, `DistillSpec`, `RlkdSpec`, `EmbedTrainSpec`, `PretrainSpec`,
`QuantizeSpec`, `ImatrixSpec`, `MergeSpec`, `FuseSpec`, `ServeSpec`, `InferSpec`, `EvalSpec`,
`DflashSpec`, `TrainMtpSpec`, `TrainDraftSpec`, `TrainDiffusionSpec`, `DecideSpec`,
`TokenizeSpec`, `VocodeSpec`, `SpeakSpec`, `TranscribeSpec`, `UpscaleSpec`, `ImageSpec`,
`ComposeSpec`, `VideoSpec`, `TrainTtsSpec`, `TrainAsrSpec`, `PackExpertsSpec`, and `BenchSpec`.
They wrap the job specs of `pmetal-core`, which define every field, default, bound and check
for the CLI, TUI, GUI, MCP server, and Python alike.

```python
import pmetal

spec = pmetal.TrainSpec(model="Qwen/Qwen3-0.6B", dataset="train.jsonl", epochs=2, lora_r=16)
spec.learning_rate = 1e-4
spec.optimizer = "muon"  # a name outside the spec's options fails type checking

spec.validation_errors()  # [] when valid, else [(field, message), ...]
spec.normalize()  # raises SpecValidationError listing every problem
spec.to_argv()  # the arguments of `pmetal train`
pmetal.TrainSpec.fields()  # every field: type, default, bounds, flag, help
spec.copy(epochs=3)  # a changed copy
```

A spec is a mutable value: it compares by fields, round-trips through `to_dict`
and `to_json`, copies and pickles.

## Training

`Trainer` runs a `TrainSpec` in this process, the run `pmetal train` makes:

```python
trainer = pmetal.Trainer(spec, callbacks=[pmetal.LoggingCallback(10)])
result = trainer.train()  # releases the GIL; Ctrl-C stops after the step
print(result.final_loss, result.weights_path)
```

Use `pmetal.finetune("Qwen/Qwen3-0.6B", "train.jsonl", epochs=1)` for a direct training call.
For explicit control over quantization, adapter configuration, and export, use the trainer interfaces backed by the same Rust job specifications.

```python
from pmetal import FastLanguageModel, SFTConfig, SFTTrainer

model, tokenizer = FastLanguageModel.from_pretrained("Qwen/Qwen3-0.6B", max_seq_length=2048, load_in_4bit=True)
model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=32, use_rslora=True)
result = SFTTrainer(
    model=model,
    train_dataset="train.jsonl",
    args=SFTConfig(output_dir="./out", num_train_epochs=1, auto_fit=True),
).train()
model.save_pretrained_gguf("./out/model.gguf", quantization_method="q4_k_m")
```

Callbacks (`ProgressCallback`, `MetricsJsonCallback`, `LoggingCallback`, or any object implementing these methods):

| Method | Called |
|---|---|
| `on_train_start()` | when the model and data are ready |
| `on_step_end(step, loss)`, `on_step_metrics(metrics)` | after each optimizer step the run logs: the first, then every `logging_steps` |
| `on_train_end()` | when the run is over, however it ended |
| `should_stop() -> bool` | after every optimizer step; true ends the run cleanly |

An exception in a callback, like Ctrl-C, ends the run after the current step
with the weights saved, and is raised from `train()`.

## GRPO with Python reward functions

`GrpoTrainer` runs a `GrpoSpec` in this process, with Python callables as rewards:

```python
def exact(prompts, completions, answer, **columns):
    # One entry per completion; `answer` is a column of the dataset's row.
    return [float(c.strip() == a) for c, a in zip(completions, answer)]


result = pmetal.grpo(
    "Qwen/Qwen3-0.6B",
    "prompts.jsonl",
    reward_funcs=[exact, length_penalty],
    reward_weights=[1.0, 0.1],  # one per function; 1 each when left out
    reward_regex=r"\d+",  # the spec's own rewards are summed in too
)
```

A reward function is `fn(prompts, completions, **columns) -> list[float]`: `prompts` (as the model
saw them, chat template applied) and `completions` are lists of strings, and every other column of
the dataset's row arrives as a keyword argument, a list with one entry per completion. Return one
number per completion. The GIL is released while the run trains and reacquired for each call, on the
scorer's thread with `async_rewards`. A completion a function cannot score is an error, not a 0: a
`None`, a result of the wrong length or a non-number is a `RewardError` (a `TrainingError`), and so is an
exception the function raises, which is the error's `__cause__`; Ctrl-C inside one is a
`KeyboardInterrupt`. `pmetal.grpo` takes the fields of `GrpoSpec` as keyword arguments, so
`reward_cmd` (an external scoring process), `reward_regex` and `reward_json_schema` work from Python
too.

## Every other command

`run` and `start` run the `pmetal` command a spec stands for, under
`pmetal-supervisor`, the runner the terminal UI, the MCP server and the desktop
app share: the command line's own behaviour, in a process group of its own (a
stop reaches what the job spawned, and no job outlives this program), with its
output redacted of credentials and bounded.

```python
pmetal.run(pmetal.MergeSpec(model_a="a", model_b="b", output="merged"))

job = pmetal.start(
    pmetal.GrpoSpec(model="Qwen/Qwen3-0.6B", dataset="prompts.jsonl"), on_event=lambda e: print(e["event"])
)
for event in job:  # events as the job writes them
    ...
job.wait()  # or job.cancel()
```

Use an async context manager when a consumer might leave the loop early.
Cancelling `wait_async()` stops the job. To stop it explicitly, call
`await job.aclose()` or use `job.close()` in synchronous code.

```python
async def train(spec):
    async with pmetal.start(spec) as job:
        async for event in job:
            print(event["event"])
        return await job.wait_async()
```

`job.cancel()` is SIGTERM to the process group, then SIGKILL after `stop_grace`
seconds (30 by default); `pmetal train` finishes its step and saves the adapter.
The job inherits the environment and working directory of the program.
`job.logs()` is the last lines it printed, `job.metrics` what it reported of its
progress, and `JobResult.stdout` its whole standard output (a `--json` result is
not cut at a log line's limit). You can also invoke the bundled CLI via
`python -m pmetal <args>`. The command line is found from `cli=`,
`PMETAL_BIN`, the one shipped in the package, then `PATH`. Failures are
`JobFailedError`; a stopped job is `CancelledError`.

## Inference

```python
# System capabilities (Apple Silicon chip, Metal 4 / NAX / ANE, unified memory)
info = pmetal.system_info()

model = pmetal.Model.load(
    "Qwen/Qwen3-0.6B",
    kv_quant=None,
    isq=None,
    lora=None,
    prefix_cache=True,
)  # lives on its own thread; supports `with` and `.close()`
model.generate("The incident report identifies the root cause as", max_tokens=16, temperature=0.0)
for piece in model.stream(
    "Deployment summary: the canary passed all health checks.", max_tokens=64
):  # sync or `async for` via `astream`
    print(piece, end="", flush=True)

# `model.architecture` returns a `ModelArchitecture` enum (36 architectures incl. DeepSeekV4, KimiLinear, Mistral4)
# `ExternalBuffer` exposes zero-copy unified-memory views via PEP 3118 (`memoryview`) and DLPack (`__dlpack__`).

pmetal.infer(
    "Qwen/Qwen3-0.6B", "Extract the order ID from: Refund requested for order PO-417.", chat=True, no_thinking=True
)  # InferSpec fields
res = pmetal.infer_with_metrics(
    "Qwen/Qwen3-0.6B", "Extract the order ID from: Refund requested for order PO-417.", chat=True
)  # InferResult
gen = pmetal.DFlashGenerator("Qwen/Qwen3-4B", "z-lab/Qwen3-4B-DFlash-b16")  # also supports `with` / `.close()`
tokens, metrics = gen.generate(prompt_ids, max_new_tokens=128, temperature=0.7, seed=1)
```

`pmetal.INFER_COMMAND_LINE_ONLY` names `InferSpec` options that require `pmetal.run(InferSpec(...))`
(such as `--benchmark`, `--profile-layers`, or `--messages-file`), and `pmetal.find_cli()` returns
the `pmetal` executable that `run()` / `start()` invoke. Sampling starts from the model's own `generation_config.json`; what you pass
overrides it. Temperature 0 or less is greedy.

For one-shot inference, use `resident_layers=0` to stream every transformer
layer from disk, or `auto_layers=True` to let the loader choose how many
layers to keep in memory. Choose one of these options per call. For models
with offloaded experts, `expert_prefetch="off"` disables prefetch for that
request only.

To quantize a resident model at load time, pass `isq="q4"` to `pmetal.infer`,
`pmetal.infer_with_metrics`, `Model.load`, or `FastLanguageModel.from_pretrained`.
This selects the dynamic GPU engine; ISQ is incompatible with layer streaming,
FP8, and LoRA. `Model.load` also accepts `kv_quant`, `kv_k_bits`, `kv_v_bits`,
`kv_group_size`, `lora`, and `prefix_cache`.

## Chat templates

Use the checkpoint's template to render a conversation before encoding it.
Configuring a template returns a new tokenizer that shares the vocabulary.

```python
import pmetal

tokenizer = pmetal.get_chat_template(pmetal.Tokenizer.from_pretrained("./model"))
prompt = tokenizer.apply_chat_template(
    [{"role": "user", "content": "Summarize: Deployment paused after the error rate rose."}], add_generation_prompt=True
)
ids = tokenizer.encode(prompt)
```

Tokenization works without a GPU. If MLX cannot initialize a device,
`pmetal.system_info()` reports `metal_available=False` and an `error` message.
Loading a model raises `pmetal.BackendError` in that case.

## The Hub

`download_model` (revision, token, GGUF quantization, verification, offline mode,
progress), `download_file`, `plan_download`, `verify_model`, `search_models`
(with how each result fits this Mac), `estimate_fit` and `upload_model`.

```python
path = pmetal.download_model("Qwen/Qwen3-0.6B", revision="main", progress=print)
pmetal.estimate_fit(path, context_length=8192, kv_cache_bits=8)
```

## Errors

Everything pmetal raises is a `pmetal.PMetalError`: `ConfigError` (a
`ValueError`), `SerializationError` (a `ValueError`), `SpecValidationError`, `HubError`, `ModelLoadError`,
`UnsupportedArchitectureError` (a `ModelLoadError`), `UnsupportedOperationError` (a `NotImplementedError`),
`TokenizerError`, `TrainingError`, `RewardError` (a `TrainingError`), `QuantizationError`, `BackendError`,
`OutOfMemoryError` (a `MemoryError`), `IoError` (an `OSError`), `CancelledError`, and `JobError`
(`JobFailedError`, `CliNotFoundError`). A Rust panic is `pyo3_runtime.PanicException`, not a crash.

## Threads

The module declares itself safe without the GIL. `Model` and `DFlashGenerator`
keep their weights on a thread of their own, so any Python thread may call them
(one generation runs at a time). Callbacks run on the thread that called
`train()`.

## Development

```bash
python stub.py            # regenerate py_src/pmetal/pmetal.pyi after a spec changes
python -m pytest tests    # about 30 seconds; no download needed
```

The suite writes a randomly initialized checkpoint for generation and training tests and
serves a fake Hub on localhost. Tests that need a real model, the network, or
a built CLI binary are skipped unless `PMETAL_TEST_MODEL_DIR` (a local model
directory), `PMETAL_TEST_HUB=1`, or `PMETAL_BIN` is set.
`python -m pytest tests/test_stubs.py` runs mypy, pyright and `mypy.stubtest`
against the stubs.

The `test-hooks` cargo feature adds functions that panic on purpose, for the
tests that check a panic is an exception; it is never in a published wheel.

### Building a wheel

```bash
just build-wheel              # abi3 wheel (CPython 3.11–3.15) into target/wheels/
just build-wheel python3.14t  # free-threaded CPython 3.14t wheel (GIL off)
```

Do not pass `--release` to maturin: it overrides the `wheel` profile in `pyproject.toml`
(`release` optimizations with `panic = "unwind"`) with the workspace's abort-on-panic
`release` profile (`import pmetal` warns, and `pmetal.UNWINDS_ON_PANIC` reports which you have).

- **Local and release CI builds (`just build-wheel`)**: sets `PMETAL_MLX_RELOCATABLE=1` and
  `no-embed-metallib`, bundling **one shared relocatable `py_src/pmetal/_bin/libpmetal_mlx.dylib`**
  (`@rpath/libpmetal_mlx.dylib`) shared by the extension module and bundled `pmetal` CLI alongside
  `mlx.metallib`. Using a private dylib name avoids `dyld` collisions if upstream `mlx`
  (`libmlx.dylib`) is imported in the same Python process.
- **Code signing**: release CI signs every Mach-O inside each `.whl` inside-out and refreshes
  PEP 427 `RECORD` digests via `scripts/sign_wheel.py` (never touching non-Mach-O `mlx.metallib`).
- **Dual-MLX memory note**: importing both upstream `mlx` and `pmetal` in one process runs two
  independent MLX Metal buffer caches against macOS's wired memory limit; clear/cap the unused
  cache (`mx.clear_cache()`) when exchanging large tensors via `ExternalBuffer`.
- **Static override**: setting `PMETAL_WHEEL_CLI_DIR` to an extracted static release CLI tarball
  reuses that tarball's `pmetal` and `mlx.metallib` (and `libpmetal_mlx.dylib` if present).

## License

MIT OR Apache-2.0
