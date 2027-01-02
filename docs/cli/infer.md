# pmetal infer

Generate text from a model: one prompt in, one completion out, with the model's chat template, tool definitions, thinking controls, LoRA adapters, speculative decoding, and opt-in per-layer profiling for supported hybrid models.

Give `--prompt`, or `--messages-file` to continue a conversation (see [Continuing a Conversation](#continuing-a-conversation)). For an interactive conversation use the Inference tab of [`pmetal tui`](/cli/tui/) or the Chat page of the desktop app; to serve a model to other programs use [`pmetal serve`](/cli/serve/).

`--model` may also be a `.gguf` file, or a directory holding one: the configuration and the tokenizer are read from the file. The dense Llama, Qwen 2, Qwen 3, Mistral, Gemma 1 to 4 and Phi 3 / Phi 4 decoders load this way (see [GGUF Checkpoints](/models/supported/#gguf-checkpoints)).

Ctrl-C, or SIGTERM (how a supervisor such as the desktop app stops it), ends the generation after the token in flight; the text so far is kept and the statistics are printed (`Stopped by: interruption`, and with `--json`, `stopped_by` is `interrupted`), and the command exits with status 130.

## Usage

```bash
pmetal infer \
  --model <MODEL> \
  --prompt <PROMPT> \
  [OPTIONS]
```

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `-m`, `--model` | required | HuggingFace model ID or local path |
| `-p`, `--prompt` | required unless `--messages-file` | Input prompt |
| `--messages-file` | none | A JSON array of chat messages to continue instead of a prompt (see [Continuing a Conversation](#continuing-a-conversation)); not with `--prompt` |
| `--lora` | none | LoRA adapter: a directory written by `pmetal train` (or any PEFT adapter directory) or its weights file |
| `--chat` | `false` | Apply the model's chat template (instruct models and `--tools` use it regardless) |
| `--system` | none | System message |
| `--image` | none | Image file shown before the prompt (repeatable, in order). Supports Qwen2/2.5/3-VL, Qwen3.5/Qwen4 MoE vision, Gemma 3 (SigLIP), Gemma 4, Llama 3.2/4 Vision, Mistral 3 / Pixtral / Mistral 4, Kimi-VL / K2.5 / Kimi-Linear (MoonViT), MiniMax-M3-VL, Inkling 2, and [Muse Glimmer](../models/supported.md#muse-glimmer-images-and-video). |
| `--video` | none | Directory of a video's frames to show a Qwen3.5-family vision model or Muse Glimmer, after the images (repeatable). The frames are its image files in natural file-name order (`frame2.png` before `frame10.png`); video files are not decoded |
| `--video-fps` | `24` | Frame rate of the `--video` frames. They are sampled to the checkpoint's rate (2 per second in the released configs, up to 600 sampled frames for Glimmer or 4 to 768 for Qwen) and time-stamped in the prompt. If omitted, the processor assumes 24 fps. For frames extracted at 2 fps, set `--video-fps 2` to preserve timing and avoid dropping most frames. |
| `--max-tokens` | model default | Maximum generation length (see [Output Length](#output-length)) |
| `--temperature` | model default | Sampling temperature; `0` is greedy |
| `--top-k` | model default | Top-k sampling; `0` disables |
| `--top-p` | model default | Nucleus sampling (0.0 to 1.0) |
| `--min-p` | model default | Min-p dynamic sampling; `0` disables |
| `--repetition-penalty` | model default | Penalty on tokens of the prompt and output (`1.0` disables; defaults to `generation_config.json` or family preset) |
| `--frequency-penalty` | model default | Penalty proportional to a token's count (`0.0` disables; defaults to `generation_config.json` or family preset) |
| `--presence-penalty` | model default | Penalty for any token that has appeared (`0.0` disables; defaults to `generation_config.json` or family preset) |
| `--seed` | random | Random seed for reproducible generation |
| `--mode` | `auto` | Sampling preset with the model card's parameters: `auto`, `thinking-general`, `thinking-coding`, `instruct-general` or `instruct-reasoning` (see [Sampling Defaults](#sampling-defaults)) |
| `--no-thinking` | `false` | Turn thinking off (the chat template's `enable_thinking`) |
| `--hide-thinking` | `false` | Leave the thinking trace out of the output |
| `--reasoning-effort` | template default | How long the model thinks, for chat templates with a `reasoning_effort` control |
| `--no-preserve-thinking` | `false` | Keep only the current turn's thinking in the prompt, for chat templates with a `preserve_thinking` control |
| `--chat-template-kwargs` | none | Extra chat template keyword arguments as a JSON object; `--no-thinking`, `--reasoning-effort` and `--no-preserve-thinking` win over the same keys |
| `--tools` | none | JSON file of tool definitions (OpenAI format) |
| `--json` | `false` | Print one JSON object on stdout instead of streaming the text: `model`, `text`, `prompt_tokens`, `generated_tokens`, `stopped_by` (`eos`, `length`, `interrupted` or `repetition`: see [Statistics](#statistics)), `seconds`, `time_to_first_token_seconds`, `model_load_seconds`, `decode_tokens_per_second` and `speculative_acceptance` (see [Statistics](#statistics)), plus `first_step_logits` when `--top-logits` is set. The banner and statistics go to stderr |
| `--top-logits` | none | With `--json`, include the first generation step's top-`k` raw `(token_id, token, logit)` entries (1–1000, sorted descending, before penalties or temperature) as `first_step_logits` |
| `--fp8` | `false` | FP8 weights (about 2x memory reduction) |
| `--isq` | `off` | Streaming in-situ quantization during load (`off`, `q4`, `q6`, `q8`, `mxfp4`, `nvfp4`, `dynamic-q4`, `dynamic-q8`, `auto`) |
| `--isq-imatrix` | none | GGUF/llama.cpp importance matrix file for AWQ norm-folding and importance-weighted ISQ quantization (requires `--isq`) |
| `--ple-model` | none | Donor checkpoint providing higher-precision Per-Layer Embedding / n-gram tables |
| `--ple-offload` | `auto` | PLE / n-gram table placement: `auto`, `on`, `off`, or `disable` |
| `--moe-top-k` | model default | Override MoE active routed experts per token (`top_k`) |
| `--moe-norm-rescale` | `false` | Apply WYN per-token α norm rescaling when overriding `--moe-top-k` |
| `--loop-layers` | none | Recurrent looped-depth execution (`START-END:PASSES[@THRESHOLD]` or bridge adapter path) |
| `--auto-layers` | off | Choose [dense layer placement](../models/supported.md#ssd-decoder-layer-streaming) or [MoE expert placement](../models/supported.md#ssd-expert-streaming) from the memory budget. Includes [Glimmer vision placement](../models/supported.md#muse-glimmer-images-and-video). Omit `--resident-layers` and `--experts-dir`. |
| `--target-ram-gb` | device working set | Optional GiB budget for `--auto-layers` or adaptive MoE offload. This estimate guides placement without enforcing a process memory limit. |
| `--resident-layers N` | disabled | Keep the first N dense decoder layers resident and [stream the remainder](../models/supported.md#ssd-decoder-layer-streaming) from safetensors. Zero streams every layer. |
| `--experts-dir` | none | Use the same local directory as `--model` for [direct MoE streaming](../models/supported.md#ssd-expert-streaming). For packed experts, see [`pmetal pack-experts`](/cli/pack-experts/). |
| `--expert-cache-mb` | auto | Cap the SSD-offloaded MoE expert RAM cache in MiB (`0` disables caching) |
| `--pin-expert-cache` | `false` | Pin cached MoE expert slabs with `mlock` |
| `--expert-cache-policy` | `slru` | Expert cache eviction policy (`slru`, `lfu`, `lru`, or `expected-reuse`) |
| `--cache-route` | `false` | Opt-in cache-aware MoE routing preferring resident experts past top-J |
| `--ple-cache-mb` | `0` | Bounded direct-mapped MiB cache for disk-backed PLE/Engram embedding rows (`0` disables) |
| `--expert-prefetch` | `auto` | Speculative SSD expert prefetching (`auto`, `on`, or `off`) |
| `--residency-bias` | `0.0` | Optional routing bias toward already-resident experts |
| `--backend` | `auto` | Generation path: `auto` (the GPU, or the ANE with `--ane`), `standard` (the GPU, whatever `--ane` says), `ane` (Apple Neural Engine), or `direct-metal` (zero-allocation direct-Metal GGUF or SafeTensors decoder with `DispatchTable` replay and GPU ordered-key sampling) |
| `--ane` | `false` | Run on the Apple Neural Engine (experimental) |
| `--ane-weights` | `int8` | ANE weight quantization format: `fp16`, `int8`, `lut6`, or `lut4` |
| `--ane-max-seq-len` | `4096` | Largest context (prompt plus output) the ANE compiles a model for. Each request gets the smallest power of two from 512 that fits it, up to this; a smaller context runs faster |
| `--prefill-step-size` | `2048` | Tokens processed per prompt prefill chunk |
| `--stop-token` | none | Extra stop token ID (repeatable) |
| `--draft-model` | none | Draft model for exact speculative decoding: a Gemma 4 MTP assistant, or with `--ane` a DFlash draft model (which runs on the GPU, drafting for the model on the ANE) |
| `--mtp` | `false` | Qwen3Next, Qwen3.5/3.6 or Qwen4 MTP with a compatible predictor |
| `--mtp-model` | bundled `mtp.*` in `--model` | External Qwen MTP checkpoint directory (needs `--mtp`) |
| `--mtp-draft-tokens` | `3` | Qwen MTP draft tokens per verify step |
| `--pld` | `false` | Enable Prompt Lookup Decoding (n-gram speculative drafting) |
| `--pld-draft-tokens` | `5` | Maximum draft tokens proposed by `--pld` per step |
| `--adaptive-verify` | `false` | Dynamically adapt speculative draft verification width |
| `--thinking-budget` | none | Soft/hard cap on reasoning tokens for thinking models |
| `--kv-quant` | engine default | KV cache quantization bits: `2`, `3`, `4`, `5`, `6`, or `8` (use `--no-kv-quant` for FP16; `0` is rejected on `infer`) |
| `--kv-k-bits`, `--kv-v-bits` | none | Key and value bits on their own, for an asymmetric cache (override `--kv-quant`) |
| `--kv-group-size` | `64` | KV cache quantization group size |
| `--kv-turboquant` | `false` | TurboQuant KV cache compression |
| `--kv-turboquant-preset` | none | Mixed-bit TurboQuant preset: `q2_5` or `q3_5` |
| `--kv-quant-preset` | none | Mixed-bit affine preset: `q2_5` or `q3_5` |
| `--kv-qjl` | `false` | QJL residual correction for 2- and 3-bit key quantization |
| `--no-kv-quant` | `false` | Use an fp16 KV cache |
| `--detect-repetition` | `false` | Stop a run that goes round a loop: the same 8 tokens four times running (`stopped_by` is `repetition`) |
| `--benchmark` | `false` | Time prompt processing and generation instead of answering, on whichever engine runs the model (see [Benchmark](#benchmark)); needs `--benchmark-prompt-tokens` |
| `--benchmark-iters` | `5` | Measured trials for `--benchmark` |
| `--benchmark-prompt-tokens` | none | Synthetic prompt length for `--benchmark` |
| `--profile-layers` | `false` | Per-layer forward profile for supported hybrid models |
| `--profile-output` | none | Write the layer profile report as pretty JSON |

Images and videos run on the native engine only: they cannot be combined with `--lora`, `--fp8`, `--experts-dir`, `--ane`, `--mtp`, `--draft-model`, `--benchmark` or `--profile-layers`.

## Examples

```bash
# Simple generation
pmetal infer --model Qwen/Qwen3-0.6B --prompt "Extract the order ID from: Refund requested for order PO-417."

# Chat template, a LoRA adapter trained with `pmetal train`
pmetal infer \
  --model Qwen/Qwen3-0.6B \
  --lora ./output \
  --chat --prompt "Summarize monotonic queues."

# FP8 quantized inference (2x memory reduction)
pmetal infer --model Qwen/Qwen3-4B --fp8 --chat --prompt "Explain LoRA in two sentences."

# With tool definitions
pmetal infer \
  --model Qwen/Qwen3-0.6B \
  --tools tools.json --prompt "What is the weather in Paris?"

# Images and videos (Qwen3.5-family vision models)
pmetal infer --model Qwen/Qwen3.5-0.8B --image photo.jpg \
  --prompt "What is in this picture?" --chat

# A video is a directory of its frames; extract them first at the rate the
# model samples (2 per second), `ffmpeg -i clip.mp4 -vf fps=2 frames/%04d.png`,
# and give that rate
pmetal infer --model Qwen/Qwen3.5-0.8B --video frames/ --video-fps 2 \
  --prompt "Describe what happens in this video." --chat

# Inference on the Apple Neural Engine
pmetal infer --model Qwen/Qwen3-4B --backend ane --ane-max-seq-len 2048 \
  --chat --prompt "Explain monotonic queues."

# Gemma 4 MTP assistant (exact speculative decode)
pmetal infer \
  --model google/gemma-4-31B-it \
  --draft-model google/gemma-4-31B-it-assistant \
  --prompt "Summarize monotonic queues." \
  --temperature 1.0 --top-k 64 --top-p 0.95

# Qwen3Next / Qwen3.6 bundled MTP (exact speculative decode)
pmetal infer \
  --model /path/to/qwen3next-with-mtp \
  --mtp --mtp-draft-tokens 3 \
  --prompt "Summarize monotonic queues." \
  --temperature 0.7 --top-k 20 --top-p 0.8

# Qwen MTP checkpoint trained with `pmetal train-mtp`
pmetal infer \
  --model /path/to/qwen3next-target \
  --mtp --mtp-model ./qwen-mtp \
  --prompt "Summarize monotonic queues." \
  --temperature 0.7

# Qwen bundled MTP with FP8 target/MTP weights and packed expert offload
pmetal infer \
  --model /path/to/qwen3next-with-mtp \
  --mtp --fp8 --experts-dir /path/to/packed_experts \
  --prompt "Summarize monotonic queues."

# Throughput benchmark with a 512-token synthetic prompt
pmetal infer --model Qwen/Qwen3-0.6B --benchmark --benchmark-prompt-tokens 512

# Profile Qwen 3.5 hybrid prefill + cached decode layers and write JSON
pmetal infer \
  --model Qwen/Qwen3.5-0.8B \
  --prompt "write a fizzbuzz program in python" \
  --chat --no-thinking --temperature 0 \
  --profile-layers \
  --profile-output qwen35_layer_profile.json
```

## Test a local model library

From the checkout, use Python 3.11+ to inventory local files without loading weights.
The default directory is `~/.lmstudio/models`. Set `PMETAL_MODEL_DIR` or supply a directory as
the first positional argument. The runner groups split GGUF files, checks
safetensors indexes and skips standalone projectors, adapters and draft models.

```sh
python3 scripts/inference_sweep.py --list
just inference-sweep --max-gib 4
just inference-sweep --only Qwen3.5 --contexts 128 512 2048 --trials 5
just inference-sweep /path/to/models --smoke-only
```

`just inference-sweep --list` inventories checkpoints without compiling or
accessing Metal. For inference, the recipe builds an optimized CLI in
`target/sweep/pmetal` with whole-program LTO disabled. The first build
compiles dependencies for this profile. Later runs reuse Cargo's cache.
Use `just inference-sweep --bin target/release/pmetal` to skip compilation
and measure an existing release build. Keep the same build profile when
comparing results. Run on an idle machine with a visible Metal device and
ample free memory.
The default 24 GiB limit applies to weight files per model. Runtime allocations
can be much larger. Use `--max-gib 0` to remove the limit.

Each model gets two fresh greedy chat runs with a known answer. A different
answer or inconsistent output triggers review. This is a text generation
sanity check even for vision models. The default benchmark measures synthetic
128- and 512-token prompts with 64 generated tokens and three timed trials
per length. Prefill timing includes sampling the first token. The benchmark
reports the remaining 63 steps as `decode_steps` and uses these to calculate
`generation_tps`. One generated token gives zero decode steps and zero
decode throughput. Use `--shared` to repeat with the native bridge disabled.

Inspect `logs/inference/<timestamp>/summary.json` for device information,
model paths, time to first token, median prefill and decode rates, and maximum
reported peak memory. Numbered directories retain commands, stdout, stderr
and any trace logs. Runs continue after individual model failures or timeouts
(`--timeout` defaults to 600 seconds per process). Exit code 1 means at least
one failure, invalid checkpoint or result needing review. Exit code 2 indicates
a setup error. Logs can contain local paths and generated text.

### Qwen4 long context and speculative decoding

Select a target explicitly and raise the weight limit for larger models. Use
`--windows` for total token budgets. For a 1,048,576-token model with 64
generated tokens, the largest benchmark prompt is 1,048,512 tokens. Start
with smaller workloads. A single timed trial still includes a separate warmup
of the same length. Million-token runs can take hours.

```sh
just inference-sweep --only Qwen4-35B-A3B-MLX-4bit --max-gib 32 \
  --windows 4096 32768 131072 --tokens 64 --trials 1 --timeout 7200

just inference-sweep --only Qwen4-35B-A3B-MLX-4bit --max-gib 32 \
  --windows 1048576 --tokens 64 --trials 1 --timeout 86400

just inference-sweep --only Qwen4-35B-A3B-MLX-4bit --max-gib 32 \
  --smoke-only --dflash /path/to/models/RadixArk/Qwen4-35B-A3B-Dflash2
```

Use `--retrieval-records` to check exact lookup separately from synthetic
throughput. The sweep writes a deterministic ledger of unique account numbers
and six-digit codes to a messages file. Each query runs in a fresh process.
By default it asks for the first, middle and last records. Set
`--retrieval-depths 10 90` to choose positions as percentages of the ledger.
These positions refer to records. Check `retrieval[].prompt_tokens` in the
summary for the actual token count, which depends on the tokenizer and chat
template. Extra text or a wrong code triggers review and exit code 1.

```sh
just inference-sweep --only Qwen4-35B-A3B-MLX-4bit --max-gib 32 \
  --smoke-only --retrieval-records 2048 --timeout 1800
```

Here `--smoke-only` skips synthetic benchmarks. The explicit lookup tests
still run. This checks one structured lookup task at the measured lengths.

A Qwen4 configuration with 10 attention
layers, two KV heads and a head width of 256 needs 20 GiB of FP16 keys and
values at 1,048,576 tokens, plus weights, recurrent state, indexer and
working buffers. Inspect memory pressure before increasing the window.

The optional speculative checks use a separate code prompt and compare
generated token IDs against greedy decoding. Qwen4 verifies one token at a
time by default. Add `--dflash-block-verify` to benchmark the experimental
batched path. Both modes flag token mismatches for review.
DFlash reports speedup including
prefill. Qwen MTP reports decode speedup. Use `--mtp` for bundled weights or
`--mtp-model /path/to/predictor` for a separate predictor. A configured
`mtp_num_hidden_layers` alone does not establish that the weights are present.

## Which Engine Decodes

A model is decoded by one of two implementations, and `pmetal infer` logs which one and why at startup (the `Engine selected` line).

- **The architecture's own engine** (from `pmetal-native-models`). Qwen3 (dense and MoE), Qwen3.5/3.6/3.8, Gemma 4 (dense, MoE and the QAT releases), Llama 4, DeepSeek V3 and gpt-oss each have one, built for that architecture's layers and cache. It is the default for these.
- **The shared model**, the one `pmetal serve` runs, for every other architecture, and for a run that asks for something only it does: `--lora`, `--fp8`, `--experts-dir`, a Gemma 4 `--draft-model`, or a KV cache mode the architecture's engine does not have (for example `--kv-quant` on Gemma 4, whose cache is not quantized).

pmetal runs a model on its architecture's own engine whenever it recognises the architecture, and on the shared model when `PMETAL_DISABLE_NATIVE_BRIDGE` is set or the run uses a LoRA adapter (`--lora`), FP8 weights (`--fp8`), expert offload (`--experts-dir`), decoder streaming (`--resident-layers` or `--auto-layers`), a Gemma 4 draft model (`--draft-model`) or a KV cache mode the architecture's engine does not have. The speeds measured so far, on 2026-11-27:

| Checkpoint | Quantization | Machine | Architecture's engine | Shared model | Ratio |
|---|---|---|---|---|---|
| [`mlx-community/Qwen3.5-0.8B-4bit`](https://huggingface.co/mlx-community/Qwen3.5-0.8B-4bit/tree/da28692b5f139cb0ec58a356b437486b7dac7462) at `da28692b` | MLX 4-bit, groups of 64 | Apple M4 Max, macOS 27.2.1 | 486.3 tok/s | 459.4 tok/s | 1.06x |

The rate is the one `pmetal infer` reports as `decode_tokens_per_second`: the tokens after the first, over the time from the first token to the last. Each figure is the median of three runs of the release build (`just build-cli`), one process per run, each started after 20 s of rest with the machine's 1-minute load average under 8:

```bash
model=$(hf download mlx-community/Qwen3.5-0.8B-4bit --revision da28692b5f139cb0ec58a356b437486b7dac7462 --quiet)
pmetal infer --model "$model" --prompt "Write a short story about a lighthouse keeper who finds a message in a bottle." \
  --chat --no-thinking --temperature 0 --max-tokens 128 --json
# the shared model: the same with PMETAL_DISABLE_NATIVE_BRIDGE=1 in front
```

On this checkpoint the two engines choose the same greedy tokens until two candidates fall within bf16 rounding of each other.

Setting `PMETAL_DISABLE_NATIVE_BRIDGE` runs the shared model whatever the checkpoint, to compare the two on the same files.

Decode speed on a laptop is not steady: on the M4 Max this was measured on, a GPU that has just been busy for a couple of seconds decodes at about half the speed of one that has rested, with either engine. Compare engines, or two builds, by running each from rest, one after the other, in both orders.

## Statistics

After the text, `pmetal infer` prints how the run went:

```text
---
Model load: 19.84s
Generated 96 tokens in 1.53s (0.77s to the first token)
Stopped by: EOS token
Decode: 63 tok/s (avg=15.90ms p50=15.80ms over 94 steps) [M4 Max]
```

- **Model load** is the time spent loading the model: its tokenizer, weights and caches. The architectures' own engines load their weights as generation starts and the shared model loads them beforehand; the figure is the same thing on both.
- **The time to the first token** runs from the start of generation, the prompt already tokenized, to the first generated token, without the model load on any engine, as mlx-lm, llama.cpp and vLLM measure it: their model is loaded before the clock starts.
- **Generated N tokens in** is the time from the first token to the last.
- **Stopped by** is what ended the run: `EOS token` (the model produced a stop token), `max length` (it generated `--max-tokens` tokens), `interruption` (Ctrl-C or SIGTERM) or `repetition loop` (`--detect-repetition`). A run a stop token or the repetition guard ends does not count the token that ended it, which is not in the reply.

`--json` gives the same figures as `model_load_seconds`, `time_to_first_token_seconds` and `seconds`, and the stop as `stopped_by`: `eos`, `length`, `interrupted` or `repetition`. Later releases may add values; read one you don't know as the run having ended for a reason this list doesn't have yet.

## Benchmark

`--benchmark` times the model the way `mlx_lm.benchmark` does: a prompt of `--benchmark-prompt-tokens` random token ids, `--max-tokens` tokens (default 256) generated greedily with the stop tokens ignored, one warm-up run and then `--benchmark-iters` timed runs, each from an empty cache. Each run reports the prompt rate (prompt tokens over the time to the first token), the generation rate (tokens over the time after the first) and the peak memory, and the averages follow. It runs on the architecture's own engine or on the shared model, whichever decodes the model, except Gemma 4's own engine, which has no benchmark yet, and with the KV cache the run asks for (`--kv-quant`, `--kv-k-bits` / `--kv-v-bits`, `--kv-quant-preset`, `--kv-qjl`, `--kv-turboquant`), built as generation builds it. It times plain generation, so it is refused, before the model loads, with `--ane`, `--mtp`, `--draft-model` or `--profile-layers`, and with images or videos.

## Quantized Checkpoints

An MLX-quantized checkpoint (an `mlx-community` 4-bit model) is run from its packed weights,
not unpacked to bf16: the native engines read the packed words, and so does the shared model
the other architectures run on (projections, embedding tables and routed experts alike). A
decode step reads a quarter of the bytes a bf16 copy would, which is most of the time it takes.
`--fp8` quantizes dense weights, so it unpacks a quantized checkpoint first. An architecture
that cannot keep a quantized checkpoint packed (for example Mllama) logs what it unpacked.

## Continuing a Conversation

`--messages-file` takes the conversation so far as a JSON array of messages, and the model answers the last one:

```json
[
  {"role": "system", "content": "Be brief."},
  {"role": "user", "content": "What does HTTP 429 indicate?"},
  {"role": "assistant", "content": "Too many requests."},
  {"role": "user", "content": "How should a client handle Retry-After?"}
]
```

```bash
pmetal infer --model Qwen/Qwen3-0.6B --messages-file chat.json
```

The roles are `system` (only first), `user`, `assistant` and `tool`; the last message must be a user's or a tool's result, and nothing but an assistant's tool call may be empty. An assistant message may carry `reasoning_content` and `tool_calls`, and a tool message a `tool_call_id`. The conversation goes through the model's chat template as it would for `--prompt` with `--chat`, and `--tools` and `--image` apply as they do there. `--system` is the same as a first system message, so give one or the other. A prompt is a conversation of one message, so the two forms give the same text. The file may be up to 32 MiB, and a problem in it is reported with the number of the message.

## Output Length

Without `--max-tokens`, the output budget is the model's own:

1. `max_new_tokens` from the model's `generation_config.json`;
2. else its `max_length`, which counts the prompt, as in transformers;
3. else the length the model's card recommends, for the families that give
   one (see [Sampling Defaults](#sampling-defaults));
4. else 32,768 tokens when the model thinks (its chat template has a
   thinking control or writes a thinking block, and thinking is on, by
   `--no-thinking` or by the template's default). That is the length the Qwen3,
   Qwen3.5 and Qwen3.6 cards recommend for most queries; a thinking model
   spends most of its budget reasoning, so a few hundred tokens stop it
   mid-thought;
5. else 256 tokens.

The budget never runs past the context window (`max_position_embeddings`)
once the prompt is in. An explicit `--max-tokens` always wins; the Qwen3.8 card
recommends up to 262,144 reasoning tokens plus 131,072 answer tokens for
long agentic tasks. `pmetal serve` applies the same rule to a request without
`max_tokens`.

## Sampling Defaults

Any sampling parameter left unset comes from the model maker's published
settings for the model's family and mode (thinking or not, or `--mode`), else
the model's `generation_config.json` read as transformers reads it, with
transformers' `GenerationConfig` defaults for the fields it leaves out: greedy
unless it sets `do_sample: true`, and temperature 1.0, top-p 1.0 and top-k 50
when sampling. `pmetal serve` fills a request's unset parameters the
same way. The family is read from `config.json` and the model's name.

| Family | Thinking | Non-thinking | Output budget |
|--------|----------|--------------|---------------|
| Qwen3 (hybrid) | 0.6 / 0.95 / 20 | 0.7 / 0.8 / 20 | 32,768 |
| Qwen3-2507 Instruct, Qwen3-Next Instruct | none | 0.7 / 0.8 / 20 | 16,384 |
| Qwen3-2507 Thinking, Qwen3-Next Thinking | 0.6 / 0.95 / 20 | none | 32,768 |
| Qwen3.5 | 1.0 / 0.95 / 20 (coding 0.6) | 0.7 / 0.8 / 20, presence 1.5 (reasoning 1.0 / 1.0 / 40, presence 2.0) | 32,768 |
| Qwen3.6 | 1.0 / 0.95 / 20 (coding 0.6) | 0.7 / 0.8 / 20, presence 1.5 | 32,768 |
| Qwen3.8, Qwen3.8-Flash-Next | 1.0 / 0.95 / 20 | 0.7 / 0.8 / 20, presence 1.5 | 32,768 |
| Gemma 4 | 1.0 / 0.95 / 64 | 1.0 / 0.95 / 64 | none |
| gpt-oss | 1.0 / 1.0 | none | none |
| Mistral Small 3.x | none | 0.15 | none |
| Magistral | 0.7 / 0.95 | none | 40,960 |
| Phi-4-reasoning | 0.8 / 0.95 / 50 | none | 32,768 |
| DeepSeek-R1 and distillations | 0.6 / 0.95 | none | none |
| DeepSeek-V3-0324 | none | 0.3 | none |
| Nemotron Nano 2 | 0.6 / 0.95 | greedy | none |

Values are temperature / top-p / top-k. Families not listed (Llama 3.x and 4,
Gemma 2/3, Phi-3/4, Mistral 7B, Cohere, Granite, SmolLM2, Qwen2.5)
publish no recommendation beyond their `generation_config.json`.

## Long Context (YaRN)

Qwen3.5, 3.6 and 3.8 run 262,144 tokens natively. For longer inputs their
cards recommend static YaRN, set in the model's `config.json`: change
`rope_parameters` in `text_config` to

```json
{
  "mrope_interleaved": true,
  "mrope_section": [11, 11, 10],
  "rope_type": "yarn",
  "rope_theta": 10000000,
  "partial_rotary_factor": 0.25,
  "factor": 4.0,
  "original_max_position_embeddings": 262144
}
```

Both of PMetal's engines then compute the rotary embedding as transformers
does (the blended frequencies, and the attention factor `0.1 * ln(factor) + 1`
on the rotated channels), and the context window, which bounds the default
output budget, becomes `original_max_position_embeddings * factor`. Static
YaRN applies the same scaling to every input, which the cards note can hurt
short texts, so enable it only for long ones, and size `factor` to the
context you need (2.0 for 524,288 tokens).

Dense Qwen3 works the same way from 32,768 tokens: its card adds

```json
"rope_scaling": {
  "rope_type": "yarn",
  "factor": 4.0,
  "original_max_position_embeddings": 32768
}
```

to `config.json`. Every architecture reads `rope_scaling` and
`rope_parameters` with the same code, which implements each `rope_type`
transformers defines (`linear`, `dynamic`, `yarn`, `longrope`, `llama3`,
`proportional`). A type an architecture cannot run is refused by name when
the model loads.

## Thinking Controls

Chat templates take keyword arguments the way Hugging Face transformers'
`apply_chat_template(messages, **kwargs)` passes them, and PMetal renders them
byte for byte the same. The flags above set the ones model makers document:

| Model | Control | Values |
|-------|---------|--------|
| Qwen3.8 | `reasoning_effort` | `xhigh` (default), `medium`, `low` |
| Qwen3.8 | `preserve_thinking` | on by default; `--no-preserve-thinking` turns it off |
| gpt-oss | `reasoning_effort` | `low`, `medium` (default), `high` |
| Qwen3 onwards, Gemma 4 | `enable_thinking` | `--no-thinking` turns it off |

Unset, each control keeps the template's own default: Qwen3 and Qwen3.8 think,
while Gemma 4 and Qwen3.5-0.8B answer directly unless
given `--chat-template-kwargs '{"enable_thinking": true}'`.

```bash
pmetal infer --model Qwen/Qwen3.8-27B --chat --reasoning-effort low \
  --prompt "Is 2^31 - 1 prime?"
```

`--reasoning-effort` or `--no-preserve-thinking` on a model whose template has
no such control is an error rather than a silent no-op, and so is a level the
template refuses. Anything else a template
reads goes through `--chat-template-kwargs`, e.g.
`--chat-template-kwargs '{"model_identity": "You are a test model."}'` on
gpt-oss.

## Layer Profiling

`--profile-layers` is currently implemented for standard `Qwen 3.5 / qwen3_next` inference. It runs one real prefill pass and one real cached decode pass using the shared inference runner, forcing MLX evaluation at each measured section so the report reflects actual wall time instead of only op scheduling overhead. It is its own mode: it cannot be combined with `--benchmark` or `--lora`.

`--mtp` is its own verifier/drafter generation backend. It supports bundled Qwen `mtp.*` weights or an external `--mtp-model` checkpoint, FP8 target/MTP weights, packed expert offload, LoRA-merged Qwen3Next targets, and checkpoints with more than one MTP predictor layer. `--backend` is ignored while MTP is active because exact speculative verification owns the decode loop. LoRA and `--experts-dir` are not combined; fuse the adapter first if you need packed expert offload.

When Gemma 4 or Qwen MTP is active, the CLI prints a `Speculative:` summary with draft
acceptance rate, accepted/attempted draft tokens, average accepted draft tokens per verify
step, and the number of target bonus/correction tokens.

Use `--profile-output <PATH>` to capture the full JSON report. The CLI summary prints:
- total layer time vs non-layer overhead
- aggregated time by layer kind (`linear_attention` vs `full_attention`)
- top section buckets within each kind
- the slowest individual layers and their main sections

That makes long-prompt hybrid profiles much easier to read when you are deciding whether the next prompt-heavy optimization should target GDN prefill, full-attention preparation/SDPA, sparse MoE combine, or decode-only paths.

## Chat Template

With `--chat` (or an instruct model, or `--tools`), PMetal wraps the prompt in the model's chat template, with `--system` as the system message, and generates the assistant's reply to it. The command answers one prompt and exits; for a multi-turn conversation use the Inference tab of [`pmetal tui`](/cli/tui/).

```bash
pmetal infer --model Qwen/Qwen3-0.6B --chat --system "Answer in one sentence." \
  --prompt "How does gradient checkpointing affect peak memory?"
```

## Tool Use

Pass OpenAI-format tool definitions with `--tools`; the model's reply carries its tool calls:

```json
[
  {
    "type": "function",
    "function": {
      "name": "get_weather",
      "description": "Get current weather",
      "parameters": {
        "type": "object",
        "properties": {
          "location": { "type": "string" }
        }
      }
    }
  }
]
```

Supported for Qwen, Llama 3.1+, Mistral v3+, and DeepSeek models.

## See Also

- [pmetal serve](/cli/serve/): OpenAI-compatible inference server
- [pmetal dflash](/cli/dflash/): Block-diffusion speculative decoding on the GPU
- [pmetal train-mtp](/cli/train-mtp/): Train an MTP predictor or assistant
- [Rust SDK](/sdk/advanced/): Programmatic inference
- [Python SDK](/python/quick-start/): Python inference
