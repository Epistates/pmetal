# Quick Start

Configure a fine-tuning job, run inference with the resulting adapter, and collect latency and throughput measurements from Python.

PMetal exposes a typed Python extension module (PyO3, one abi3 wheel for CPython 3.11 and later).
It needs macOS 14 or later on Apple Silicon.

## Installation

Install `pmetal` when released on PyPI (`pip install pmetal`), or build from a checkout with [maturin](https://www.maturin.rs):

```bash
cd crates/pmetal-py
pip install maturin
maturin develop --profile wheel
```

`just build-wheel` builds the `abi3` wheel (CPython 3.11–3.15) sharing one relocatable `libpmetal_mlx.dylib` between the extension and bundled CLI (`just build-wheel python3.14t` builds the free-threaded CPython 3.14t wheel with `PYTHON_GIL=0`). See [Full Control](/python/full-control/) for zero-copy `ExternalBuffer` (`memoryview` / DLPack), dual-MLX memory notes, and async streaming.

## Fine-Tuning

```python
import pmetal

result = pmetal.finetune(
    "Qwen/Qwen3-0.6B",
    "train.jsonl",
    lora_r=16,
    learning_rate=2e-4,
    epochs=3,
)
print(f"Loss: {result.final_loss}, Steps: {result.total_steps}, adapter: {result.weights_path}")
```

`finetune` takes the fields of [`TrainSpec`](/python/full-control/#the-job-specs): the same options,
defaults and checks as `pmetal train`. Ctrl-C stops the run after the current step and keeps the
weights.

## Inference

```python
# One prompt (the model is loaded for the call)
text = pmetal.infer("Qwen/Qwen3-0.6B", "Extract the order ID from: Refund requested for order PO-417.", chat=True, no_thinking=True)
print(text)

# With a LoRA adapter
text = pmetal.infer(
    "Qwen/Qwen3-0.6B",
    "Summarize the escalation policy for overdue invoices.",
    lora="./output/adapter_model.safetensors",
)

# Sampling options are InferSpec's; a sampling option you leave out takes the model's own value
text = pmetal.infer("Qwen/Qwen3-0.6B", "Draft a maintenance notice for a planned database migration.", temperature=0.8, max_tokens=512, seed=1)
# Inspect Apple Silicon chip, Metal 4 / NAX / ANE, and memory
info = pmetal.system_info()
print(info["gpu_name"], info["total_memory_bytes"] / (1024**3), "GB")

# One prompt with decode throughput and stop metrics
res = pmetal.infer_with_metrics("Qwen/Qwen3-0.6B", "Extract the order ID from: Refund requested for order PO-417.", chat=True, no_thinking=True)
print(res.text, f"({res.num_generated} tokens in {res.generation_seconds:.2f}s)")
```

For many prompts against one model, keep a `Model` loaded:

```python
model = pmetal.Model.load("Qwen/Qwen3-0.6B")
print(model.generate("The incident report identifies the root cause as", max_tokens=16, temperature=0.0))
for piece in model.stream("Deployment summary: the canary passed all health checks.", max_tokens=64):
    print(piece, end="", flush=True)
```

For quantized model loading, adapter configuration, and supervised or reward-based training, see [Model and trainer interfaces](full-control.md#model-and-trainer-interfaces).

## See Also

- [Full Control](/python/full-control/): specs, callbacks, running any command, the Hub
- [Rust SDK](/sdk/advanced/): Rust equivalent API
