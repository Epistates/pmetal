# Full Control

Advanced Python SDK usage: job specs, callbacks, running any `pmetal` command, and the Hub.

## The job specs

31 `pmetal` subcommands expose typed spec classes (`TrainSpec`, `GrpoSpec`, `PreferenceSpec`,
`DistillSpec`, `RlkdSpec`, `EmbedTrainSpec`, `QuantizeSpec`, `MergeSpec`, `FuseSpec`, `ServeSpec`,
`InferSpec`, `ImageSpec`, `ComposeSpec`, `VideoSpec`, `UpscaleSpec`, `SpeakSpec`, `TranscribeSpec`,
`PackExpertsSpec`, `TrainMtpSpec`, `TrainDraftSpec`, `TrainDiffusionSpec`, and the rest). They wrap
`pmetal-core` job specs so defaults, bounds, and validation match the CLI, TUI, GUI, and MCP server.

```python
import pmetal

spec = pmetal.TrainSpec(
    model="Qwen/Qwen3-0.6B",
    dataset="train.jsonl",
    epochs=2,
    lora_r=16,
    optimizer="muon",
    lr_schedule="wsd",
    wsd_decay_style="cosine",
)
spec.learning_rate = 1e-4

spec.validation_errors()   # [] when valid
spec.normalize()           # raises SpecValidationError listing every problem
spec.to_argv()             # the arguments of `pmetal train`
spec.lora_config()         # the adapter config the spec asks for, as a dict
spec.training_config()     # the optimisation settings, as a dict
pmetal.TrainSpec.fields()  # every field: type, default, bounds, flag, help
```

Misspelled fields and wrongly typed values are errors that name the field, and type checkers
reject them (`TrainSpec(epochz=3)`, `spec.optimizer = "sgdd"`).

## Training with callbacks

```python
class Collect:
    def __init__(self):
        self.losses = []

    def on_step_end(self, step, loss):
        self.losses.append(loss)

    def should_stop(self):
        return len(self.losses) > 1 and self.losses[-1] < 0.05

trainer = pmetal.Trainer(spec, callbacks=[Collect(), pmetal.LoggingCallback(10)])
result = trainer.train()
```

| Method | Called |
|--------|--------|
| `on_train_start()` | when the model and data are ready |
| `on_step_end(step, loss)`, `on_step_metrics(metrics)` | after each optimizer step the run logs: the first, then every `logging_steps` |
| `on_train_end()` | when the run is over, however it ended |
| `should_stop() -> bool` | after every optimizer step; true ends the run cleanly |

`pmetal.ProgressCallback(total_steps)`, `pmetal.LoggingCallback(log_every)` and
`pmetal.MetricsJsonCallback(path)` are the trainer's own. An exception in a callback, like Ctrl-C,
ends the run after the current step with the weights saved, and is raised from `train()`.

## GRPO with Python reward functions

`pmetal.grpo(model, dataset, reward_funcs=[...], reward_weights=[...], **GrpoSpec fields)` (or
`pmetal.GrpoTrainer(spec, reward_funcs, reward_weights, callbacks).train()`) runs `pmetal grpo` in
this process with Python callables as rewards:

```python
import json
import pmetal

def valid_json(prompts, completions, **columns):
    # prompts and completions are lists of strings, one entry per completion; every other
    # column of the dataset's row arrives as a keyword argument (a list, one entry per completion).
    def ok(text):
        try:
            json.loads(text)
            return 1.0
        except ValueError:
            return 0.0
    return [ok(c) for c in completions]

def matches_answer(prompts, completions, answer, **columns):
    return [float(a in c) for c, a in zip(completions, answer)]

result = pmetal.grpo(
    "Qwen/Qwen3-0.6B",
    "prompts.jsonl",
    reward_funcs=[valid_json, matches_answer],
    reward_weights=[0.5, 1.0],
    num_generations=8,
)
print(result.total_steps, result.output_dir)
```

The weights multiply each function's rewards before they are summed with each other and with the
spec's own (`reasoning_rewards`, `reward_cmd`, `reward_regex`, `reward_json_schema`, ...). The GIL
is released while the run trains and taken for each call (on the scorer's thread with
`async_rewards=True`). A completion a function cannot score is an error, not a zero: returning
`None`, the wrong number of rewards or a non-number raises `pmetal.RewardError` (a `TrainingError`),
as does an exception in the function, which is the error's `__cause__`. See
[`pmetal grpo`](/cli/grpo/#rewards) for the reward commands and verifiers the spec adds.

## Running any command

`pmetal.run(spec)` runs the `pmetal` command a spec stands for under the job supervisor the TUI, MCP
server and GUI share (its own process group, credentials redacted from its output, a stop that reaches
what the job spawned), so everything the command line does is reachable (and `python -m pmetal <args>` invokes the bundled CLI directly):

```python
pmetal.run(pmetal.MergeSpec(model_a="a", model_b="b", output="merged"))

job = pmetal.start(
    pmetal.GrpoSpec(model="Qwen/Qwen3-0.6B", dataset="prompts.jsonl"),
    on_event=lambda event: print(event["event"]),
)
for event in job:          # training commands stream their events
    ...
result = job.wait()        # JobFailedError if the command fails; job.cancel() to stop it
```

`job.cancel()` sends SIGTERM to the job's process group and SIGKILL after `stop_grace` seconds;
`pmetal train` finishes its step and saves the adapter first. The command line is found from `cli=`,
then `PMETAL_BIN`, then the copy shipped in the package, then `PATH`.

## Model and trainer interfaces

`FastLanguageModel`, `FastVisionModel`, `FastModel`, `SFTConfig`, `SFTTrainer`, `GRPOConfig`,
`GRPOTrainer`, and `get_chat_template` expose the native execution engines through Python.
The following example loads quantized weights and configures a rank-stabilized adapter.

```python
from pmetal import FastLanguageModel, SFTConfig, SFTTrainer

model, tokenizer = FastLanguageModel.from_pretrained(
    "Qwen/Qwen3-0.6B",
    max_seq_length=2048,
    load_in_4bit=True,
)
model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=32, use_rslora=True,
)
result = SFTTrainer(
    model=model,
    train_dataset="train.jsonl",
    args=SFTConfig(output_dir="./out", num_train_epochs=1, auto_fit=True),
).train()
model.save_pretrained_gguf("./out/model.gguf", quantization_method="q4_k_m")
```

## Model loading, streaming, and metrics

```python
tokenizer = pmetal.Tokenizer.from_pretrained("Qwen/Qwen3-0.6B")
ban_id = tokenizer.encode("ban")[0]

model = pmetal.Model.load("Qwen/Qwen3-0.6B")
output = model.generate(
    "Invoice processing completed",
    temperature=0.7,
    seed=42,
    logit_bias={ban_id: -100.0},
)
# Token-by-token streaming iterator (TextStream)
for chunk in model.stream("Invoice processing completed", max_tokens=64):
    print(chunk, end="", flush=True)

# One-shot inference returning InferResult (text, num_generated, generation_seconds,
# stopped_by_token, stopped_by_length)
res = pmetal.infer_with_metrics("Qwen/Qwen3-0.6B", "Extract the order ID from: Refund requested for order PO-417.", chat=True)
```

`Model` keeps its weights on a thread of its own: it is safe to share between threads, generation
releases the GIL, and Ctrl-C stops it at the next token. `pmetal.GenerationConfig` bundles sampling
settings; what a config leaves unset takes the model's own default. `pmetal.ModelArchitecture`
exposes detected architectures, and `pmetal.INFER_COMMAND_LINE_ONLY` lists `InferSpec` flags that
only apply when invoked via `pmetal.run(InferSpec(...))` rather than in-process `pmetal.infer()`.

`pmetal.DFlashGenerator(target, draft).generate(prompt_ids, seed=...)` does block-diffusion
speculative decoding; its tokens are the target's own.

## System inspection and CLI discovery

```python
info = pmetal.system_info()   # GPU name, cores, Metal 4 / NAX / ANE, unified memory
cli = pmetal.find_cli()       # Path to the `pmetal` binary used by run() / start()
```

## Hub operations

```python
path = pmetal.download_model("Qwen/Qwen3-0.6B", revision="main", verify="size", progress=print)
single = pmetal.download_file("Qwen/Qwen3-0.6B", "config.json")
pmetal.verify_model(path).is_complete
pmetal.plan_download("Qwen/Qwen3-0.6B").total_bytes
pmetal.search_models("qwen3 0.6b", limit=5)            # each result carries its fit on this Mac
pmetal.estimate_fit(path, context_length=8192, kv_cache_bits=8)
report = pmetal.upload_model("./output/fused", "me/my-model")  # returns UploadReport
```

## Zero-copy buffers (`ExternalBuffer`) & Free-threaded Python

`ExternalBuffer` exposes unified-memory tensor views via PEP 3118 (`memoryview(buf)`) and DLPack
(`__dlpack__`, `__dlpack_device__`, backed by `ExternalBufferView`) for NumPy/PyTorch/JAX/MLX
interop without host copies. `Job` supports `async with pmetal.start(spec) as job:` and
`await job.wait_async()`. Free-threaded CPython 3.14t wheels declare `gil_used = false`.

PMetal wheels bundle a private `@rpath/libpmetal_mlx.dylib` so importing both upstream `mlx`
(`libmlx.dylib`) and `pmetal` in one process never collides in `dyld`. Because the two runtimes
still maintain separate MLX Metal buffer caches against macOS's wired memory limit, call
`mx.clear_cache()` (or configure cache limits) when exchanging large tensors across both.

## Tokenizer

```python
tokenizer = pmetal.Tokenizer.from_pretrained("Qwen/Qwen3-0.6B")
ids = tokenizer.encode("Invoice processing completed")
text = tokenizer.decode(ids)
```

## Errors

Everything pmetal raises is a `pmetal.PMetalError`: `ConfigError` (a `ValueError`),
`SerializationError` (a `ValueError`), `SpecValidationError`, `HubError`, `ModelLoadError`,
`UnsupportedArchitectureError` (a `ModelLoadError`), `UnsupportedOperationError` (a `NotImplementedError`),
`TokenizerError`, `TrainingError`, `RewardError` (a `TrainingError`), `QuantizationError`, `BackendError`,
`OutOfMemoryError` (a `MemoryError`), `IoError` (an `OSError`), `CancelledError`, and `JobError`
(`JobFailedError`, `CliNotFoundError`).

## See Also

- [Quick Start](/python/quick-start/): the short form
- [Rust SDK](/sdk/advanced/): Rust equivalent
