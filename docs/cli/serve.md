# pmetal serve

Serve inference requests over HTTP and WebSocket with OpenAI, Anthropic Messages, and Ollama clients. The release CLI and Homebrew build include the server.

For text-only serving from source, use
`cargo build -p pmetal --release --no-default-features --features serve`.
Add the corresponding `speech`, `image`, `music`, `video` or `distributed`
features for optional endpoints. The `product` bundle enables all five.

**Readiness.** A successful `/health` response means the process is listening. Cached model IDs can appear in `/v1/models` before loading finishes. For a named adapter, wait for the adapter ID, then send a representative inference request and validate its response before routing traffic.

The server always decodes on the shared model, not on an architecture's own engine as [`pmetal infer`](/cli/infer/#which-engine-decodes) does for the architectures that have one. Greedy output is the same except where two tokens are within bf16 rounding of each other, and the shared model decodes at 60% to 100% of the engines' speed (the low end is Qwen3.5).

## Usage

```bash
pmetal serve --model <MODEL> [--tts-model <SPEECH_MODEL>] [--stt-model <TRANSCRIPTION_MODEL> [--stt-aligner <ALIGNER>]] [--image-model <IMAGE_MODEL>] [OPTIONS]

# Audio and image super-resolution in one process, or image super-resolution alone
pmetal serve --image-model kandinskylab/Kandinsky-ImageSR-2.0 --image-quant q8 --port 8080
```

The server listens as soon as it starts and loads its models behind it. `/health` answers from the start; `/v1/models` lists a model once it has loaded and warmed up (so the first request is as quick as the rest), and a request for a model still loading gets `503` with a `Retry-After` header. A model that fails to load stops the server with its error.

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `-m`, `--model` | none | The language model: a model ID or local path; a `.gguf` file serves with its tokenizer read from the file (see [GGUF Checkpoints](/models/supported/#gguf-checkpoints)). May be left out when a media model (`--tts-model`, `--stt-model`, `--image-model`, `--image-gen-model`, `--music-model`, `--video-model`), `--dynamic`, `--lan`, or `--peer` is given |
| `--tts-model` | none | A Qwen3-TTS model to serve on `/v1/audio/speech` (see [Text to speech](#text-to-speech)), beside the language model or alone |
| `--tts-voice` | none | A voice for a Qwen3-TTS Base model to clone at load, as `NAME=RECORDING.wav` (or FLAC, MP3, M4A and the other formats the transcription route reads); repeat for several. A transcript beside the recording (`RECORDING.txt`) is read with it |
| `--allowed-controls` | none | Comma-separated allowlist of TTS control tags/directives permitted on `/v1/audio/speech` (empty allows all) |
| `--stt-model` | none | A Qwen3-ASR model to serve on `/v1/audio/transcriptions` (see [Speech to text](#speech-to-text)), beside the other models or alone |
| `--stt-aligner` | none | A Qwen3-ForcedAligner model, which times each word of a transcript (`timestamp_granularities[]=word`); needs `--stt-model` |
| `--image-model` | none | A Kandinsky ImageSR 2.0 bundle directory or Hub repo ID to serve on `/v1/images/upscale` (see [Image super-resolution](#image-super-resolution)), beside the other models or alone |
| `--image-quant` | `none` | Transformer quantization for `--image-model`: `none` (BF16), `q8`, `q4`, `mxfp4`, or `nvfp4` |
| `--image-gen-model` | none | A FLUX.1 model (Hub repo ID or local path) to serve on `/v1/images/generations` and `/v1/images/edits` |
| `--image-gen-quant` | `q4` | Weight quantization for `--image-gen-model`: `none` (BF16), `q8`, `q4`, `mxfp4`, or `nvfp4` |
| `--music-model` | none | An ACE-Music-V1-Flash bundle (Hub repo ID or local path) to serve on `/v1/audio/music` |
| `--music-precision` | `4bit` | Weight precision for `--music-model`: `4bit`, `8bit`, or `bf16` |
| `--music-staged` | `false` | Unload ACE-Music stages sequentially instead of keeping LM, DiT, and Decoder resident |
| `--video-model` | none | A Wan2.2 / Wan2.1 Diffusers bundle or Hub repo ID to serve on `/v1/videos/generations` (see [Video generation](#video-generation)) |
| `--video-precision` | `q4` | On-load quantization for `--video-model`: `q4`, `q8`, `bf16`, `mxfp4`, or `nvfp4` |
| `--video-staged` | `false` | Stage UMT5, transformer(s), and VAE sequentially between pipeline phases when serving `--video-model` |
| `-p`, `--port` | `8080` | Port to listen on |
| `--host` | `127.0.0.1` | Address to bind. The default is this machine only; binding another address without `--api-key` logs a warning |
| `--api-key` | none | API key clients must send (`Authorization: Bearer <key>` or `x-api-key: <key>`); repeatable. The `PMETAL_API_KEY` environment variable (comma-separated) sets the same without the key appearing in the process list. With none, the server is open: keep it on loopback |
| `--cors-origin` | none | Browser origin whose pages may call the server (CORS), or `*` for any; repeatable. Without one, no CORS headers are sent |
| `--request-timeout` | `1800` | Seconds one request may run before the server ends it (a 504, or an error frame in a stream); `0` for no limit |
| `--cache-limit` | `256` | Megabytes of freed GPU buffers kept for reuse (MLX's buffer cache). A server holds several models, so it keeps a little: more is a touch faster, less holds less memory, `0` keeps none |
| `--max-seq-len` | the model's window, within memory | Context length held per sequence (prompt plus output); see [Context length](#context-length) |
| `--auto-layers` | off | Choose [dense layer placement](../models/supported.md#ssd-decoder-layer-streaming) or [MoE expert placement](../models/supported.md#ssd-expert-streaming) from the memory budget. Includes [Glimmer vision placement](../models/supported.md#muse-glimmer-images-and-video). Omit `--resident-layers` and `--experts-dir`. |
| `--target-ram-gb` | device working set | Optional GiB budget for `--auto-layers` or adaptive MoE offload. This estimate guides placement without enforcing a process memory limit. |
| `--resident-layers N` | disabled | Keep the first N dense decoder layers resident and [stream the remainder](../models/supported.md#ssd-decoder-layer-streaming) from safetensors. Zero streams every layer. |
| `--experts-dir` | none | Use the same local directory as `--model` for [direct MoE streaming](../models/supported.md#ssd-expert-streaming). For packed experts, see [`pmetal pack-experts`](/cli/pack-experts/). |
| `--expert-cache-mb` | auto | Host RAM cache budget in MiB for offloaded MoE experts (auto-planned if unset) |
| `--pin-expert-cache` | `false` | Lock the host RAM expert cache arena with `mlock` to prevent swap eviction |
| `--expert-cache-policy` | `slru` | Eviction policy for the offloaded expert cache: `slru`, `lfu`, `lru`, or `expected-reuse` |
| `--cache-route` | `false` | Opt-in cache-aware MoE routing preferring resident experts past top-J |
| `--ple-cache-mb` | `0` | Bounded direct-mapped MiB cache for disk-backed PLE/Engram embedding rows (`0` disables) |
| `--expert-prefetch` | `auto` | Async background MoE expert SSD prefetch policy: `auto`, `on`, or `off` |
| `--residency-bias` | none | Additive router logit bonus for RAM-cached experts during selection |
| `--moe-top-k` | none | Override active MoE experts per token (e.g. `16` to expand Qwen4-35B-A3B from `k=8`) |
| `--moe-norm-rescale` | `false` | Scale MoE routing weights by `sum(top-r)/sum(top-k_train)` |
| `--loop-layers` | none | Loop middle decoder layers `START-END:PASSES[@THRESHOLD]` (e.g. `12-27:2` or `12-27:3@0.15`) or path to a loop adapter |
| `--ple-model` | none | Checkpoint (Hub ID or local path) supplying higher-precision PLE / n-gram weights for Gemma 4 or Qwen4-Exp |
| `--ple-offload` | `auto` | Stream or drop PLE / n-gram tables: `auto` (offload when > 2 GiB), `off`, `on`, or `disable` |
| `--fp8` | `false` | Quantize weights to FP8 (E4M3) at load time, about 2x memory savings |
| `--isq` | none | In-situ quantization mode applied at load time: `off`, `q4`, `q6`, `q8`, `mxfp4`, `nvfp4`, `dynamic-q4`, `dynamic-q8`, or `auto` |
| `--kv-quant` | engine default | KV cache quantization bits: `8` (q8_0), `4` (q4_0) or `0` (fp16) |
| `--kv-k-bits` | none | Asymmetric K cache quantization bits (`2`..`8`, overrides `--kv-quant` for keys) |
| `--kv-v-bits` | none | Asymmetric V cache quantization bits (`2`..`8`, overrides `--kv-quant` for values) |
| `--no-kv-quant` | `false` | Use an fp16 KV cache |
| `--kv-group-size` | `64` | KV cache quantization group size |
| `--kv-turboquant` | `false` | TurboQuant KV cache compression |
| `--kv-turboquant-preset` | none | TurboQuant quality preset: `q2_5` or `q3_5` |
| `--ane` | `false` | Generate on the Apple Neural Engine (experimental). A model the ANE cannot run is an error, not a quiet GPU run |
| `--ane-max-seq-len` | `4096` | Largest context (prompt plus output) the ANE compiles a model for |
| `--draft-model` | none | Speculative drafter: a Gemma 4 assistant or DFlash draft model on the GPU (or, with `--ane`, a GPU DFlash drafter verified on the ANE) |
| `--mtp` | `false` | Enable Qwen3.5/3.6/3.8 bundled multi-token-prediction speculative decoding on the GPU |
| `--mtp-model` | none | External MTP checkpoint directory (used with `--mtp`) |
| `--draft-tokens` | drafter default | Draft tokens proposed per speculative step |
| `--pld` | `false` | Enable zero-config Prompt Lookup Decoding (n-gram matching over prompt and generated tokens) |
| `--speculate` | none | Speculative decoding strategy: `auto`, `off`, `mtp`, or `pld` |
| `--plain` | `false` | Disable the compact live 24-bit TrueColor Braille stderr HUD |
| `--draft-tree-budget` | none | Adaptive verification tree node budget for DFlash `--draft-model` |
| `--adaptive-verify` | `false` | Dynamically adjust DFlash speculative draft width from acceptance rate |
| `--continuous-batch` | `false` | Serve requests together (see [Continuous batching](#continuous-batching)) |
| `--cb-max-slots` | `8` | Requests running at once |
| `--cb-max-queue-depth` | `256` | Requests that may wait for a slot |
| `--cb-block-size` | `32` | Tokens per block that admission counts KV memory in |
| `--cb-max-blocks` | `0` | KV blocks that may be reserved at once (`0` is what the device can hold beside the model) |
| `--cb-exact` | `false` | One forward per request. Use this for reproducible comparisons with streamed models, which decode per request even when continuous batching is enabled. |
| `--adapter` | none | Pre-load a named LoRA adapter at startup as `NAME=PATH`; repeatable. Adapters are also hot-swappable at runtime via `/v1/adapters` |
| `--lora` | none | Pre-load a single LoRA adapter from a bare filesystem `PATH` (directory or safetensors file) |
| `--max-adapters` | `32` | Maximum number of hot-loaded LoRA adapters kept in memory |
| `--max-concurrent` | `16` | Maximum concurrent requests admitted before returning 429 |
| `--max-body-bytes` | `67108864` | Maximum HTTP request body size in bytes (64 MiB default) |
| `--max-choices` | `16` | Maximum `n` choices a request may ask for |
| `--prefix-cache-entries` | `64` | Maximum cached prompt prefixes |
| `--prefix-cache-mb` | `2048` | Memory budget in MiB for the prefix KV cache |
| `--prefix-cache-disk` | none | Directory for persistent SSD spillover and warm restarts of KV/recurrent prefix caches |
| `--prefix-cache-disk-mb` | `8192` | Maximum SSD disk budget in MiB for persisted prefix caches |
| `--pd-role` | `standalone` | Disaggregated serving role: `standalone`, `prefill`, or `decode` (`distributed` feature) |
| `--prefill-bind` | none | Listen address for disaggregated prefill KV streaming (`--pd-role prefill`) |
| `--prefill-peer` | none | Prefill worker address to pull KV chunks from (`--pd-role decode`) |
| `--kv-codec` | `raw` | Wire codec for disaggregated KV transfer: `raw` or `symmetric_int8` |
| `--max-models` | `2` | Maximum resident models kept in the dynamic multi-model LRU pool |
| `--dynamic` | `false` | Run in dynamic daemon mode without preloading a startup model |
| `--dist` | none | Distributed execution mode (`tensor` for multi-Mac tensor parallelism) |
| `--peer` | none | Static LAN peer (`NAME=URL`, e.g. `studio=http://mac-studio.local:8080`) for `model@peer`; repeatable |
| `--lan` | `false` | Enable automatic LAN peer discovery and `<model>@<peer>` aggregation |
| `--web-search` | `false` | Enable live web retrieval when requests supply `web_search_options` |
| `--check-request` | none | Validate a JSON request payload offline without loading weights, print a JSON report, and exit (`0` = valid, `2` = invalid) |

`PMETAL_CLUSTER_NAME` overrides the default cluster discovery name (`pmetal-default`) when compiled with `distributed`.

## Examples

```bash
# Start server
pmetal serve --model Qwen/Qwen3-0.6B --port 8080

# Require an API key
PMETAL_API_KEY=change-me pmetal serve --model Qwen/Qwen3-0.6B

# Serve several requests at once
pmetal serve --model Qwen/Qwen3-0.6B --continuous-batch --cb-max-slots 16

# Serve a pre-fused adapter model
pmetal fuse \
  --model Qwen/Qwen3-0.6B \
  --lora ./output \
  --output ./output/fused
pmetal serve --model ./output/fused --port 8080

# A language model and a voice in one process
pmetal serve --model Qwen/Qwen3-0.6B --tts-model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice

# Speech in and out beside a language model, with word timings
pmetal serve --model Qwen/Qwen3-0.6B \
  --tts-model mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16 \
  --stt-model mlx-community/Qwen3-ASR-1.7B-8bit \
  --stt-aligner Qwen/Qwen3-ForcedAligner-0.6B

# Image super-resolution alone
pmetal serve --image-model kandinskylab/Kandinsky-ImageSR-2.0 --image-quant q8 --port 8080
```

## API Compatibility

The server speaks the OpenAI, Anthropic, and native Ollama wire formats, plus live multi-LoRA adapter and cluster introspection routes:

- `POST /v1/chat/completions`: chat completions (streaming and non-streaming, tool calling, token logprobs, images and videos)
- `POST /v1/responses` and `GET /v1/responses`: the OpenAI Responses API over HTTP (text and image input, function tools, structured output, streaming events) and RFC 6455 WebSocket; server-side state such as `previous_response_id` is refused by name
- `POST /v1/completions`: text completions; `echo` with `logprobs` scores the prompt too
- `POST /v1/embeddings`: embeddings, 17 architectures via `forward_hidden`
- `POST /v1/rerank` (and `/rerank`): document reranking
- `POST /v1/messages`: Anthropic-compatible messages, with SSE streaming and image blocks
- `POST /v1/messages/count_tokens`: the input tokens a messages request would use
- `POST /v1/audio/speech`: text to speech in OpenAI's shape, the audio streamed as it is synthesized (see [Text to speech](#text-to-speech))
- `POST /v1/audio/transcriptions`: speech to text in OpenAI's shape, with word timestamps (see [Speech to text](#speech-to-text))
- `POST /v1/audio/music`: ACE-Music-V1-Flash text-to-song synthesis (with `--music-model`, `music` feature)
- `POST /v1/images/generations` and `POST /v1/images/edits`: FLUX.1 image generation and editing (with `--image-gen-model`, `image` feature)
- `POST /v1/images/upscale`: tiled Kandinsky ImageSR 2.0 super-resolution via multipart, JSON base64, raw binary, or SSE streaming (see [Image super-resolution](#image-super-resolution))
- `POST /v1/videos/generations` (and `/v1/video/generations` alias): Wan2.2 / Wan2.1 video generation via JSON (`prompt`, optional `image_path` / `last_image_path`), returning MP4, MOV, MKV, WebM, or GIF bytes or `b64_json` output (see [Video generation](#video-generation))
- `GET /v1/models`, `GET /v1/models/{*id}`, and `DELETE /v1/models/{*id}`: list loaded base models and registered LoRA adapters, describe one, or evict a dynamically loaded model
- `GET /v1/adapters`, `POST /v1/adapters`, `DELETE /v1/adapters/{*name}`: inspect, hot-load, and unload LoRA adapters with bit-exact base weight restoration
- `POST /v1/prompt_cache/flush`: clear cached prompt prefixes
- `GET /api/version`, `/api/tags`, `/api/ps`, `POST /api/show`, `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`, `/api/pull`, `DELETE /api/delete` (and `/ollama/api/*` aliases): native Ollama API with NDJSON streaming
- `GET` / `POST /v1/cluster/peers`: inspect or register LAN federation peers
- `GET /v1/cluster/rdma`, `POST /v1/cluster/previews`, `GET /v1/cluster/incompatible-peers`, `GET /v1/cluster/election`: Thunderbolt 5 RDMA, ranked placement planning, and cluster election status (when compiled with `distributed`)
- `GET /admin` and `GET /admin/api/overview`: embedded zero-dependency admin control plane and JSON overview
- `GET /v1/metrics`: serving metrics as JSON (throughput, memory, prefix cache, continuous batcher, active adapter)
- `GET /metrics`: Prometheus / OpenMetrics metrics
- `GET /health`: liveness check

Request bodies are capped at 64 MiB, room for base64-encoded images and video frames.

## Images and Videos

Five families read media in chat messages, on both chat endpoints, streaming or not. Vision checkpoints from other families are refused with a 400 until their processor and tower are wired into `pmetal-serve`:

| Family | Reads | Checked against |
|--------|-------|-----------------|
| Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Qwen3-VL-MoE, Qwen3.5 / 3.6 / 3.8, Qwen4 (`qwen4_exp`, `qwen4_moe`), and Qwen2.5-Omni / Qwen3-Omni-MoE / Fish-Omni vision checkpoints | images and videos | [`pmetal infer --image`](/cli/infer/): the same prompt tokens and the same greedy reply, token for token |
| Gemma 4 (`gemma4`, `gemma4_unified` with `vision_config`) | images | Gemma 4 vision tower + multimodal embedder |
| Llama 3.2 Vision (Mllama) | images | transformers' processor and `generate`: the same prompt tokens and the same greedy reply, token for token |
| [Muse Glimmer 1.5](../models/supported.md#muse-glimmer-images-and-video) with a vision tower | images and video frames | Still image features checked against the 4-bit checkpoint unpacked to float32. Video features checked with a small Transformers fixture. |
| Inkling 2 (`inkling2`, `inkling2_loop`) | images | Inkling 2 vision encoder |

On `/v1/chat/completions`, a message's `content` is a list of parts:

| Part | Shape |
|------|-------|
| Text | `{"type": "text", "text": "..."}` |
| Image | `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}` |
| Video | `{"type": "video", "video": ["data:image/png;base64,...", ...]}` or `{"type": "video", "video": {"frames": [...], "fps": 30}}` |

An image is any format the `image` crate decodes (PNG, JPEG, WebP, GIF, BMP, TIFF), sent inline
as a `data:image/...;base64,` URI; `image_url` may also be the URI string itself, and the
`input_image` part type is read the same way. `detail` is accepted and has no effect: the
checkpoint's own processor sizes every image from the pixel budget in its
`preprocessor_config.json`, as the reference processor does, so a request can't ask for more or
fewer tokens per image. A video is its decoded frames, each one such a URI; `fps` is the rate of
the frames you send, which the processor samples down to its own rate (2 per second in the
released configs) and uses to time-stamp them in the prompt (24 is assumed when it is absent, as
the reference processor assumes). Video files are not decoded: extract the frames and send those.

Each request can include up to 512 images and video frames combined, with at most 50 megapixels
per image or frame and 200 megapixels in total. For Glimmer, all source frames count toward
these limits. The server checks each frame’s base64 and image header before sampling. It decodes
the pixel data only for selected frames, so corruption confined to skipped pixel data may go
undetected. Messages may mix images, videos and text in any order, and later turns may add more. The Qwen and Llama 3.2 Vision model cards show the image before the question, which
is what `pmetal infer --image` sends.

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3.5-0.8B",
    "messages": [{"role": "user", "content": [
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$(base64 -i photo.png)"'"}},
      {"type": "text", "text": "Describe this image in one sentence."}
    ]}]
  }'
```

On `/v1/messages`, an image is a block
`{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "..."}}`.

Each image and video goes to the model's own chat template as an item of its message, where you
put it among the text, so its placeholder lands exactly where the reference processor's
`apply_chat_template` puts it. The tokens count toward `usage.prompt_tokens` and must fit in
`--max-seq-len` with room to generate.

- **Qwen3.5 family:** the checkpoint's processor expands each placeholder to the media's tokens,
  one per 32×32 pixels after resizing. The released budget keeps up to 16.7 megapixels (16,384
  tokens), so a 640×480 picture is 300 tokens and a 12-megapixel photo about 11,700: the default
  context (see below) holds a couple of those; raise `--max-seq-len` for more. The vision
  tower loads with the first request that carries media and stays loaded.
- **Llama 3.2 Vision:** each image is one `<|image|>` token; the processor fits it into up to four
  560×560 tiles, and the text model's cross-attention layers read them. Text after an image
  attends to that image, up to the next one. The model's template refuses a system message
  alongside images, and the 400 says so. Videos are refused.
- **Gemma 4 vision:** the patch-budget processor resizes images keeping aspect ratio into up to 280 soft tokens (default; divisible by `3 × 16`), embeds them via `Gemma4VisionModel` + `Gemma4MultimodalEmbedder`, and pre-fills with bidirectional intra-image attention. Videos are refused.

Refused with a 400 that says why:

- a remote `http(s)` image URL, a file path, any other URL scheme, or an uploaded `file_id`: the
  server fetches and reads nothing on a client's behalf, so send the bytes inline
- a `video_url` part, audio, and any other part type
- `mm_processor_kwargs`: media are preprocessed with the checkpoint's settings, and an override
  ignored silently would change what the model sees
- images or videos sent to a model that cannot read them; the error names the model.

A prompt with media runs on the single-request path even with `--continuous-batch`, and never
touches the prefix cache: both key a prompt by its token ids, and every image's tokens are the
same placeholder id whatever the image shows. Text-only requests are unaffected.

Serving a decision model (a Clef release, recognized by its `joint_head_config.json`) starts a
different router: `POST /v1/systemone` answers typed questions about a state, next to
`GET /v1/models` and `GET /health`. A decision model never generates, so the generation flags do
not apply. See [pmetal decide](/cli/decide/) for the request and response bodies.

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-0.6B", "messages": [{"role": "user", "content": "Summarize: Deployment paused after the error rate rose."}]}'
```

### Slow streaming clients

Read the response continuously and move expensive processing off the read loop.
PMetal stops a request if another token would exceed its unread event budget.
The engine reserves a final event for the error and immediately frees the
producer to serve other requests. Discard a partial response on a stream error.

The default engine queues allow up to 256 unread tokens per single request
and 512 per continuous batch slot. With generated logprobs the limit is at
most 128 tokens and decreases as the requested alternative count grows.
Prompt logprobs have a separate event slot. These limits apply between the
engine and the reply assembler. Network and client buffers can add their own
delay.

### Continuous batching

`--continuous-batch` serves requests together instead of one after another. The
scheduler re-forms the batch after every step, so a request starts as soon as a
slot is free and leaves the step it finishes; each step decodes one token for
every running request and runs one chunk of the prompt that is prefilling, so a
long prompt delays the others by a chunk and no more.

A model with a batched forward decodes all running requests in one forward,
reading the weights once however many there are. Those are Llama, Mistral, Qwen 2
and 3, Qwen3-MoE, Gemma 1 and 2, Phi and Phi-4, and Cohere (not Cohere 2 or
Command R+), with `FusedBatchKVCache` — supporting fp16, quantized (`q8_0`, `q4_0`,
asymmetric K/V), and TurboQuant caches — and only when the model has no sliding
window and a plain RoPE: a scaled RoPE (Llama 3 bands, YaRN, LongRoPE, dynamic
NTK) takes the one-forward-per-request path, and so does every Granite release
(a Granite's residual multiplier has no place in the batched forward). Gemma 3 and
4, gpt-oss, the hybrid models (Qwen 3.5 and later, Nemotron-H, Granite 4.0-H),
DeepSeek, Llama 4, sliding-window caches, and the other architectures decode one
forward per request.

Batch composition can change floating-point results enough to change a
greedy choice. The [Qwen3 replay](../audits/implementation.md#dense-decoder-streaming)
shows an example. For reproducible comparisons with solo or streamed decoding,
use `--cb-exact`. It runs a separate forward pass and cache per request.

For non-looped Qwen3Next models, `PMETAL_BATCH_GDN=1` experimentally groups
recurrent layers across concurrent greedy requests. Attention retains per-request
cache offsets. Sampling, requested log probabilities or `--cb-exact` disable this
optimization for the step. Grouping may change near-tie decisions.

OpenAI, Responses, Anthropic Messages and Ollama generation use the same
prefix-cache namespace policy. A trusted gateway can set `x-cache-salt` per
tenant. Clients sharing a namespace may reuse each other's prefixes. Immediate
batch submission failures propagate to the API. The queue depth covers requests
waiting for the model thread and requests waiting for prefill. At capacity,
HTTP generation returns 429 with a one-second retry interval. The model thread
offers the scheduler a step after at most 16 consecutive jobs. This bounds the
number of intervening jobs, though a single long job may still delay a step.
Batch time to first token includes the model thread wait. Admission failures detected
later on the model thread can terminate a stream after its headers were sent.
Requests carrying different active LoRA adapters (or the base model) run
together in the same step through per-slot `ActiveLoraBatch` dispatch without
draining active slots. Unregistering an adapter waits only for slots currently
bound to that adapter. The pump reserves room for a terminal
event and retires stalled streams after at most 512 unread token events, or 128
when log probabilities are requested. The default channel also budgets 16 KiB
for unread alternative token IDs and scores, with room for at least one token.
This estimate excludes allocator overhead and HTTP buffers.

A request that begins with tokens an earlier request already ran reuses their
K/V. For a hybrid model the cached prefix holds the recurrent state beside the
K/V, so it serves a request that repeats a whole earlier prompt (a chat's next
turn) but not one that diverges inside it.

The scheduler's options are listed in the table above (`--cb-max-slots`, `--cb-max-queue-depth`,
`--cb-block-size`, `--cb-max-blocks` and `--cb-exact`).

A request reserves its worst case (prompt plus `max_tokens`) while it runs, so
none is ever preempted; one that does not fit waits, and a small request may pass
it only so many times before it holds the line. A client that hangs up frees its
slot at once.

### Context length

Without `--max-seq-len`, each sequence gets the model's context window
(`max_position_embeddings`, or the YaRN-stretched length), capped so the
weights plus a full-length fp16 KV cache per sequence (per continuous-batching
slot) fit in 70% of the device's working set; never under 4096. A request's
cache grows with its sequence, so a long window costs memory only when a
request fills it. A long prompt prefills in chunks that shrink as the context
deepens, so no chunk's attention runs long enough for the GPU watchdog to
stop it. Pass `--max-seq-len` for a shorter (or longer) context.

### Output length

A chat or text completion without `max_tokens` (or `max_completion_tokens`)
gets the model's own budget, by the rule `pmetal infer` uses (see
[Output Length](/cli/infer/#output-length)): `generation_config.json`, else
the model card's length, else 32,768 tokens for a thinking model, else 256,
inside the context window and `--max-seq-len`.

### Sampling defaults

Sampling parameters a request leaves out (temperature, top-p, top-k, min-p,
the penalties) take the model maker's settings for the model's family and for
whether it is thinking, else its `generation_config.json` with transformers'
defaults for what it leaves out (greedy unless `do_sample` is true), as in [`pmetal infer`](/cli/infer/#sampling-defaults). Pass
`"temperature": 0` for plain greedy decoding (no default penalties then).

### Thinking controls

Chat completions accept OpenAI's top-level `reasoning_effort` and a
`chat_template_kwargs` object, both handed to the model's chat template as
keyword arguments, exactly as `apply_chat_template(messages, **kwargs)` takes
them (a value inside `chat_template_kwargs` wins). Qwen3.8 reads
`reasoning_effort` (`xhigh`, `medium`, `low`), `enable_thinking` and
`preserve_thinking`; gpt-oss reads `reasoning_effort` (`low`, `medium`,
`high`). A level the model refuses is a 400.

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3.8-27B", "reasoning_effort": "low",
       "chat_template_kwargs": {"preserve_thinking": false},
       "messages": [{"role": "user", "content": "Summarize: Deployment paused after the error rate rose."}]}'
```

For multi-turn conversations, send an assistant turn's thinking back as
`reasoning_content` next to its `content`; a `<think>…</think>` left at the
head of `content` is split out the same way. `/v1/messages` maps
`"thinking": {"type": "disabled"}` (or `"enabled"`) to `enable_thinking`.

### Reasoning in replies

A model that reasons before it answers gets its reasoning returned apart from
the answer, and `content` holds the answer only. Chat completions put it in
`message.reasoning_content`, and when streaming in `delta.reasoning_content`
chunks ahead of the `delta.content` ones, as other OpenAI-compatible servers
do. `/v1/messages` answers with a `thinking` block ahead of the `text` block
(streamed as `thinking_delta`s); its `signature` is empty, since a local
model's thinking is not signed. Qwen3-family `<think>…</think>` (including a
block the chat template opens itself), DeepSeek-R1, Phi-4-reasoning,
Magistral's `[THINK]`, Gemma 4's thought channel and gpt-oss's `analysis`
channel are recognised; the markers themselves appear in neither field.
Logprobs cover the answer's tokens.

### Quantized checkpoints

An MLX-quantized checkpoint (an `mlx-community` 4-bit model, say) keeps its
projections, its embedding tables and its routed experts packed in memory: MLX's
quantized matmul (and, for experts, its quantized gather) reads the packed words,
so a decode step reads a quarter of the bytes a bf16 copy would and runs that much
faster. This holds for Llama, Qwen 2, 3, 3-MoE, 3.5 and Qwen4-Exp, Mistral, Cohere, Gemma 1 to
4 (dense and mixture-of-experts), Phi-3 and 4, Llama 4, Granite, DeepSeek,
Nemotron-H and gpt-oss. Mllama and the encoder and diffusion models
unpack to bf16 as they load, and the log says so. `--fp8` quantizes dense weights,
so it unpacks them first.

### Speculative decoding

A drafter speeds a single-request decode up without changing what it says: it
proposes a few tokens, the model checks all of them in one forward, and the
longest agreeing run is kept. A reply is what the model alone gives (greedy
decoding gives its exact tokens) or is drawn from the same distribution
(sampling), through the same sampler: temperature, top-k, top-p, min-p, the
penalties, `logit_bias`, a seed and a JSON-schema grammar all behave as they do
without a drafter.

| Flag | Drafter | Target |
|------|---------|--------|
| `--mtp` | the model's own multi-token-prediction head (the `mtp.*` weights bundled in the checkpoint) | Qwen3.5, 3.6, 3.8 |
| `--mtp-model <dir>` | the same head, read from a checkpoint of its own | with `--mtp` |
| `--draft-model <id or path>` | a Gemma 4 assistant, or a DFlash draft model | Gemma 4; Qwen, Llama, Mistral, Gemma, Phi, DeepSeek and GPT-OSS for DFlash |
| `--draft-tokens <n>` | tokens a round proposes (default 3 for MTP, the assistant's own setting, the DFlash block size) | |

```bash
pmetal serve --model Qwen/Qwen3.5-0.8B --mtp
pmetal serve --model Qwen/Qwen3-4B --draft-model z-lab/Qwen3-4B-DFlash-b16
```

The drafter is loaded and checked against the model at startup: one for another
model family, or of another hidden or vocabulary size, is an error then, not on
the first request. With `--ane`, `--draft-model` still means a DFlash draft model
that drafts on the GPU for the model on the ANE.

What it does not do:

- Log-probabilities (the reply's or the prompt's) and images decode on the plain
  path: the verifier's rows are read for checking, not kept. The reply is the
  same either way; the request just does not speed up.
- A drafter reads no prefix cache, so `usage.prompt_tokens_details.cached_tokens`
  is 0, and the target runs on a float KV cache (`--kv-quant` and `--kv-turboquant`
  are refused with a drafter).
- Continuous batching serves many requests at once and a drafter one at a time:
  `--mtp` or `--draft-model` with `--continuous-batch` is an error.
- Tokens stream a round at a time (up to the drafted length together) instead of
  one by one.

How many drafted tokens the model accepted is in `/v1/metrics`
(`speculative_acceptance_rate`) and `/metrics`
(`pmetal_speculative_drafted_tokens_total`, `pmetal_speculative_accepted_tokens_total`).

### Counting tokens

`POST /v1/messages/count_tokens` takes the body of a messages request that shapes
the prompt (`model`, `messages`, `system`, `tools`, `tool_choice`, `thinking`)
and answers `{"input_tokens": N}`. The count is of the prompt `/v1/messages`
would run: the same chat template, tools and thinking setting, images expanded to
the tokens the model reads them as, tokenized by the model's tokenizer. Nothing is
generated.

### Scoring a prompt

`/v1/completions` with `echo: true` and `logprobs: N` returns the prompt's own
log-probabilities ahead of the completion's, as loglikelihood evaluation reads
them: `logprobs.tokens`, `token_logprobs`, `top_logprobs` and `text_offset` cover
the prompt's tokens and then the generated ones, with `null` for the first
token (nothing precedes it). `max_tokens: 0` scores the prompt and generates
nothing. `top_logprobs` holds the `N` likeliest tokens at each position, the
chosen one among them when it is one of them. The prompt is prefilled in full (the
prefix cache is not read), and streams as the first chunk, with its text. It
needs the GPU engine: `--ane` refuses it, and `--continuous-batch` runs such a
request on the single-request path.

### Metrics

`GET /metrics` serves Prometheus text; a scraper that asks for
`application/openmetrics-text` gets OpenMetrics, anything else text exposition
format 0.0.4. Like every route but `/health` it needs an API key when the server
has one (Prometheus sends it as `Authorization: Bearer <key>`).

| Series | Meaning |
|--------|---------|
| `pmetal_http_requests_total{route,method,status}` | requests answered, by the route's pattern |
| `pmetal_http_request_duration_seconds{route,method}` | seconds to the response headers (a streamed reply's end is in the generation series) |
| `pmetal_http_requests_in_flight` | requests being handled, scrapes included |
| `pmetal_generation_requests_total`, `pmetal_tokens_total{kind}` | generations finished; prompt, cached-prompt and completion tokens |
| `pmetal_time_to_first_token_seconds`, `pmetal_generation_duration_seconds`, `pmetal_generation_tokens_per_second` | histograms per generation; the last is completion tokens over the generation's whole time, the prompt included, not the decode rate |
| `pmetal_speculative_drafted_tokens_total`, `pmetal_speculative_accepted_tokens_total` | the drafter's work; accepted over drafted is the acceptance rate |
| `pmetal_requests_running`, `pmetal_requests_queued`, `pmetal_request_capacity` | requests holding a slot, waiting for the model, and the limit before a 429 |
| `pmetal_continuous_batching_active_slots`, `pmetal_continuous_batching_queued_requests` | the batching scheduler |
| `pmetal_prefix_cache_entries`, `_bytes`, `pmetal_prefix_cache_hits_total`, `_misses_total` | the prefix cache |
| `pmetal_memory_active_bytes`, `_peak_bytes`, `_cache_bytes` | GPU memory MLX holds |
| `pmetal_build_info{version,model}`, `pmetal_start_time_seconds` | what runs, and since when |

`/v1/metrics` keeps its JSON: totals, mean latencies, `rolling_tokens_per_second`
(completion tokens over the requests' whole time, the prompt included) and the speculative counts.

### Text to speech

With `--tts-model`, `POST /v1/audio/speech` speaks a line in OpenAI's request shape, in the
voices of a Qwen3-TTS model. What the voices are depends on the kind of model:

- **CustomVoice** (`Qwen3-TTS-12Hz-1.7B-CustomVoice`, `-0.6B-CustomVoice`): its named speakers.
- **VoiceDesign** (`Qwen3-TTS-12Hz-1.7B-VoiceDesign`): one voice, `designed`, which
  `instructions` describes in plain words ("a warm, low voice, unhurried").
- **Base** (`Qwen3-TTS-12Hz-1.7B-Base`, `-0.6B-Base`): the voices cloned at load from the
  recordings `--tts-voice NAME=RECORDING.wav` names, each a few seconds of one speaker. With a
  transcript of the recording beside it (`RECORDING.txt`), the model reads the recording itself
  too, and continues the voice more closely.

The fields:

| Field | Meaning |
|-------|---------|
| `model` | the speech model's id, as `/v1/models` lists it |
| `input` | the text, up to 4096 characters |
| `voice` | one of the model's voices: a CustomVoice model's speakers are `aiden`, `dylan`, `eric`, `ono_anna`, `ryan`, `serena`, `sohee`, `uncle_fu`, `vivian` (Aiden and Ryan are English speakers) |
| `instructions` | how to say it, in plain words: `"quietly, almost a whisper"`; for a VoiceDesign model, the voice itself. The 0.6B and Base models read none, and refuse them by name |
| `response_format` | `wav` (the default): the whole clip as one file; `pcm`: raw 16-bit little-endian mono at 24 kHz (the `x-sample-rate` header says so), streamed as it is synthesized |
| `seed` | the take: the same seed reads the line the same way, another seed reads it anew (pmetal's extension; default 1) |
| `language` | a language name, or `auto` (the default) to let the model tell (pmetal's extension) |
| `temperature`, `top_k`, `top_p`, `repetition_penalty` | how freely the codes are drawn (pmetal's extensions): the model's defaults are 0.9, 50, 1 and 1.05; a `temperature` of 0 draws greedily |

`speed` other than 1, `stream_format: "sse"` and the compressed formats (`mp3`, `opus`, `aac`,
`flac`) are refused by name. With `pcm` the first audio arrives as soon as two 80 ms frames are
decoded, before the line is finished; a client that disconnects stops the synthesis.

```bash
curl -s http://127.0.0.1:8080/v1/audio/speech -H 'content-type: application/json' \
  -d '{"model": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "input": "Your build finished.",
       "voice": "aiden", "instructions": "warm and unhurried", "response_format": "pcm"}' \
  | play -t raw -r 24000 -e signed -b 16 -c 1 -
```

On an M4 Max the first audio of a sentence reaches the client in about 55–60 ms, and a clip is
synthesized at about 4x real time; the model holds about 4 GB of GPU memory.

### Speech to text

With `--stt-model`, `POST /v1/audio/transcriptions` transcribes a recording sent as
`multipart/form-data`, in OpenAI's request shape, with a Qwen3-ASR model:

| Field | Meaning |
|-------|---------|
| `file` | the recording, up to 25 MB and 2 hours: WAV (8-, 16-, 24- or 32-bit integer or 32-bit float samples), FLAC, MP3, AAC or ALAC in M4A or MP4, Opus in Ogg, AIFF or CAF, as macOS decodes them, at any rate and with any number of channels; the channels are averaged and the audio resampled to the model's 16 kHz |
| `model` | the transcription model's id, as `/v1/models` lists it |
| `prompt` | words the recording is likely to hold, as plain words: `"TurboClipboard mcpotion pmetal"`; product names, people and jargon come out spelled as given more often |
| `language` | the language spoken, as an ISO 639 code (`en`) or by name (`English`); left out, the model tells it |
| `response_format` | `json` (the default): `{"text"}`; `text`: the transcript alone; `verbose_json`: the `task`, `language`, `duration` (seconds) and `text` |
| `timestamp_granularities[]` | `word`, with `verbose_json`: each word as `{"word", "start", "end"}` (seconds), timed by the model `--stt-aligner` names |

A recording longer than 20 minutes (3 minutes when its words are timed) is transcribed in chunks
cut at its quietest moment near each limit, and the transcripts joined with a space (none between
Chinese or Japanese text). A recording with no speech comes back as empty text, and a transcript
that falls into a loop has the loop collapsed, as the reference does.

Words are timed in every language the aligner reads. Japanese and Korean need a dictionary to
split them into words, so their word timings need pmetal built with the `japanese-word-timings`
or `korean-word-timings` feature (`cargo install pmetal --features
serve,japanese-word-timings,korean-word-timings`), and are refused by name without it. Japanese
splits as the UniDic dictionary splits it, as close to the reference's splitter as makes no
difference to the timings: on 20 FLEURS recordings, 99% of the reference's word edges fall in the
same places, and 99% of those are timed to the same 80 ms step. A number is one word, where the
reference times each digit. Korean words are its spaced words (`졸업했다`), each timed by its
morphemes (`졸업` `했` `다`); the reference returns a word's stem and ending apart (`졸업`
`했다`), and so more words. On 20 FLEURS recordings 98% of the word edges both give are within
80 ms of each other.

Segment timestamps, `srt` and `vtt`, `stream` and a `temperature` other than 0 are refused by
name: the transcript is decoded greedily and sent whole. WebM and Vorbis, which macOS does not
decode, are refused too.

```bash
curl -s http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@note.wav -F model=mlx-community/Qwen3-ASR-1.7B-8bit -F language=en \
  -F prompt="TurboClipboard mcpotion pmetal" \
  -F response_format=verbose_json -F 'timestamp_granularities[]=word'
```

The 8-bit 1.7B model is the one to start with: across 203 LibriSpeech utterances its word error
rate is 2.05% on test-clean and 5.17% on test-other (2.10% and 5.05% in bf16), and on an M4 Max
it transcribes a 10 s recording in about 250 ms with 2.3 GB of GPU memory. Where latency or
memory is tighter, `mlx-community/Qwen3-ASR-0.6B-8bit` transcribes it in about 120 ms with
0.9 GB (2.29% and 6.26%). The aligner adds about 50 ms and 1.7 GB.

Two choices follow the reference's vLLM backend rather than its transformers wrapper, on
purpose. The encoder attends within windows of 8 s, as the model was built to; the transformers
encoder builds that window mask but never applies it, so every frame there sees the whole
recording. And a prompt is tokenized with the model's own pre-tokenizer; the transformers
wrapper swaps in another one, which splits a `prompt`'s CamelCase words apart.

### Image super-resolution

With `--image-model`, `POST /v1/images/upscale` serves Kandinsky ImageSR 2.0 (`none`, `q8`, `q4`, `mxfp4`, or `nvfp4` via `--image-quant`) either standalone or alongside language/speech models. Requests accept `multipart/form-data` (`file` or `image` binary upload) or `application/json` (`image` as base64 or a `data:image/...;base64,...` URI), capped at 64 MiB:

| Field | Default | Meaning |
|-------|---------|---------|
| `file` / `image` | required | Uploaded image bytes (multipart) or base64 / data URI (`json`) |
| `model` | loaded `--image-model` | Image model id listed by `/v1/models` |
| `upscale_factor` | `4` | Scale factor per pass: `1`, `2`, or `4` |
| `recursive` | `1` | Recursive passes (`1..=16`) feeding each pass output back into the next |
| `creativity` | model default | Calibrated creativity level `0..=8` (mutually exclusive with `one_step_t`) |
| `one_step_t` | model default | Explicit flow timestep in `(0, 1)` (mutually exclusive with `creativity`) |
| `overlap` | `0.25` | Fractional low-resolution tile overlap in `[0, 1)` |
| `color_fix` | `none` | Tone matching: `none`, `adain`, or `wavelet` |
| `bit_depth` | `8` | Output bit depth (`8` or `16`) |
| `quality` | `92` | JPEG encoder quality (`1..=100`) |
| `target_width`, `target_height` | none | Optional Lanczos3 target size (preserves aspect if only one is set) |
| `staged`, `vae_tiling` | `false` | Low-memory staged execution or per-tile VAE tiling |
| `response_format` | `png` | `png`, `jpeg`, `webp` (binary body + `X-PMetal-*` headers), or `b64_json` (`{"created", "data": [{"b64_json"}], "meta"}`) |
| `stream` | `false` | When `true`, returns `text/event-stream` (`event: progress` per tile/pass, `event: complete` with `b64_json` & metadata) |

Non-streaming responses set `x-pmetal-tiles`, `x-pmetal-passes`, `x-pmetal-elapsed-ms`, and `x-pmetal-timestep` headers.

```bash
# Multipart upload returning an upscaled PNG
curl -s http://127.0.0.1:8080/v1/images/upscale \
  -F file=@photo.png -F upscale_factor=2 -F color_fix=wavelet -o photo_2x.png

# JSON base64 with recursive passes and SSE tile progress
B64=$(base64 < photo.png)
curl -s http://127.0.0.1:8080/v1/images/upscale \
  -H 'content-type: application/json' \
  -d "{\"image\": \"$B64\", \"upscale_factor\": 2, \"recursive\": 2, \"stream\": true}"
```

### Video generation

Start `pmetal serve` with `--video-model Wan-AI/Wan2.2-TI2V-5B-Diffusers` (plus `--video-precision bf16` and optional `--video-staged`) and submit `application/json` requests to `POST /v1/videos/generations`. Provide `image_path` (and optional `last_image_path`) for image-to-video. Set `format` to `"mp4"` (default), `"mov"`, `"mkv"`, `"webm"`, or `"gif"`, and `response_format` to `"binary"` (default) or `"b64_json"`.

:::note
The prebuilt release binary and the Homebrew formula both ship this command (they are built with
`--features product`). If you build PMetal yourself, `serve` is opt-in:
`cargo install pmetal --features product`.
:::

## See Also

- [pmetal infer](/cli/infer/): Single-prompt inference
- [pmetal upscale](/cli/upscale/): Image, GIF, and video super-resolution, also served on `/v1/images/upscale`
- [pmetal video](/cli/video/): Wan2.2 / Wan2.1 text-to-video and image-to-video generation, also served on `/v1/videos/generations`
- [pmetal decide](/cli/decide/): Decision-model requests, also served on `/v1/systemone`
- [pmetal mcp](/cli/mcp/): MCP server for Claude Desktop and Claude Code
- [Feature Flags](/configuration/feature-flags/): Enable the serve feature
