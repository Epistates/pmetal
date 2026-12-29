# Apple Silicon implementation report

26 December 2026 · working tree based on `4cd86040`

The [baseline review](apple-silicon-0.9.2.md) describes the code before these changes. This report tracks implementation and evidence separately. The measurements cover one M4 Max with 128 GB. They cannot establish fleet-wide leadership.

## Model coverage

The [configuration matrix](model-configs.csv) records 55 released configs and four extracted text towers. The integration test checked 1,259 fields across 55 configs routed to 31 architectures. These checks cover routing and deserialization only. GLM-5 now reads nested rotary parameters and Llama 4 Scout accepts a numeric attention temperature toggle. Packed projection aliases that collide now fail before weight assignment.

[MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/raw/ce7f4df87d2e05262f5775f373dac4772f134041/config.json) now routes to a sparse text decoder with centered norms, a causal block indexer per KV group and clipped SwiGLU. It uses separate index slots in the same cache as the attention keys and values. Single-token decoding gathers the selected blocks. Prefill tiles the score computation and uses masked attention.

The independent comparison uses MLX-LM 0.32.2 and a synthetic two-layer text model. It checks all 1,248 logits for two sequences, including a dense layer, routed experts, shared experts, partial blocks, cached decoding and rollback. The tiled prefill case compares 25,248 logits over two 263-token sequences. Its maximum absolute error was below 0.0000007. A second miniature model uses the released 128-wide heads, four KV groups and 16 blocks of 128 keys. All 196,704 full-sequence logits matched exactly over two 2,049-token inputs. The cache checks on both longer cases cover the first 13 positions. The 4-bit run checks that the index projection and stacked experts remain packed. The [published weights](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/blob/ce7f4df87d2e05262f5775f373dac4772f134041/model.safetensors.index.json) mix MXFP8 projections and packed NVFP4 experts.

The mixed loader reinterprets MXFP8 bytes as packed words, preserves E8M0 block exponents and stacks NVFP4 weights with one reciprocal global scale per expert and projection. The [NVFP4 layout](https://docs.vllm.ai/projects/compressed-tensors/en/stable/api/compressed_tensors/compressors/nvfp4/) places the first value in the low nibble. This path uses weight-only inference with floating-point activations. With `--experts-dir` pointing to the original model directory, the loader reads resident tensors by byte range and streams routed experts directly from the safetensors shards. It reads the per-expert divisors at startup and fetches the packed weights and block scales on demand. The memory planner accounts for the index cache, expert cache and read buffers separately.

All 89,109 text tensor names matched the headers across 48 release shards. The non-routed text tensors occupy 15,987,872,256 bytes on disk. Runtime memory also includes temporary buffers, caches and activations. The full published index reports 250,103,411,200 bytes across all towers. Full-scale inference remains unverified.

The mixed fixture splits payloads from scale tensors across two safetensors shards. It decodes FP4 from a lookup table and MXFP8 from exponent bytes to create a dense MLX-LM reference. For the two 13-token sequences the maximum absolute error across full, chunked and rollback checks was below 0.00000084. With the published block geometry and 2,049 tokens, the maximum absolute error across 196,704 full-sequence logits was below 0.00000201. Each mixed fixture runs with resident experts, uncached streaming and cached streaming. The short case forced small read windows and recorded 84 uncached expert reads. With caching, four reads and 80 hits served the same routes.

A separate two-layer fixture used the three original NVFP4 projections from layer 14, expert 0 of the pinned release. The other weights were synthetic. All three execution modes stayed within 0.00000266 of the dense MLX-LM reference. To generate this optional fixture, pass `--expert-shard /path/to/model-00001-of-00048.safetensors` instead of `--mixed`. The generated files include the selected expert weights and should stay local.

```sh
workdir=$(mktemp -d)
python3 scripts/minimax_sparse_reference.py "$workdir/dense"
python3 scripts/minimax_sparse_reference.py "$workdir/packed" --quantize
python3 scripts/minimax_sparse_reference.py "$workdir/tiled" --tiled
python3 scripts/minimax_sparse_reference.py "$workdir/blocks" --release-blocks
python3 scripts/minimax_sparse_reference.py "$workdir/mixed" --mixed
python3 scripts/minimax_sparse_reference.py "$workdir/mixed-long" --mixed --release-blocks
for checkpoint in "$workdir/mixed-long" "$workdir/mixed" "$workdir/dense" "$workdir/packed" "$workdir/tiled" "$workdir/blocks"
do
    PMETAL_MINIMAX_REFERENCE="$checkpoint" cargo test --locked --profile ci -p pmetal-models --lib sparse_minimax_mlx_reference -- --ignored --nocapture
done
```

The wrapper and extracted text tower remain unsupported for each of these releases. Their released configs identify work beyond the existing decoders.

- [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/raw/08c8657f02291e11b6f6b63e0e16014f8e748518/config.json) uses compressed KV and index sharing across layers, Engram tables and a distinct expert scoring function.
- [Step-5-Preview](https://huggingface.co/stepfun-ai/Step-5-Preview/raw/364b3b03fed2477aa0953fe855a2c4c8c48ee3cc/config.json) needs head-wise gates, per-layer rotary bases and fractions, sparse attention, router bias and clipped SwiGLU.

The [matrix runner](../../scripts/check_model_configs.py) checks full revisions and SHA-256 digests, extracts the text towers and creates a temporary manifest. It reads the supplied Hub caches first and downloads missing public config files only. For gated configs, populate an authorized cache first. Add `--offline` to require the local files.

```sh
python3 scripts/check_model_configs.py --cache "$HOME/.cache/huggingface/hub"
```

Muse Glimmer 1.5 30B text inference uses the checkpoint chat template. The LM Studio 4-bit conversion has F16 scales and BF16 block norms. MLX promotes this combination to F32. Casting the linear inputs down to F16 in MLX-LM reproduced the initial PMetal divergence at token 45 on the planets prompt. PMetal now retains the promoted activations and all 418 packed projections and tables. This increases activation and KV memory relative to F16. The shared output splitter reads the recipient header across tokens. The CLI and server route self messages to reasoning and user and commentary messages to visible text. Unrecognized recipients are suppressed. The checkpoint accepts reasoning effort levels from low through xhigh. With this template, `--no-thinking` hides reasoning while the model still spends tokens on it. A response that reaches its token limit inside a self message can have empty visible text. Adapter training, tool calls and million-token inference remain unqualified.

For sequential decoding, Glimmer bounds the dense history of 39 local layers at 2,048 tokens each and retains the entire history for 13 global layers. The logical FP32 payload for one 65,536-token sequence falls from 6,656 MiB to 1,820 MiB. This calculation excludes buffer slack, temporary attention allocations and the current prefill chunk. Actual peak memory at that length remains unmeasured. Explicit quantization retains full history. Automatic Q8 selection compares storage costs first.

### Muse Glimmer images and video

The offline regression test compares a non-square RGB input with a Pillow and Transformers fixture. It checks Lanczos resizing, duplicated temporal patches, learned positions with zero-padded bilinear interpolation, local and full attention, pixel shuffle, projection and normalization. A second fixture compares four distinct frames against Transformers and against independent frame pairs. The batched path reads each streamed block once across both pairs. Regenerate the tiny model with `scripts/glimmer_vision_reference.py`.

On `lmstudio-community/Muse-Glimmer-1.5-30B-MLX-4bit`, the packed encoder retained 300 quantized projections. Promoting their activation precision resolved repeated zero token IDs on the 128×128 PMetal icon. The encoder produced finite features for the 32, 128 and 256 pixel icons. For the 128 pixel icon the root-mean-square error across 106,496 projected values was 0.00001593 against the same checkpoint unpacked in float32 with Transformers 5.25.1. This is a feature comparison on one image.

When asked to read the two letters on the 128×128 app icon, the CLI returned `PM` and stopped at EOS. With low reasoning effort and greedy decoding, all 47 generated IDs matched between 8 GiB (17 resident layers) and 28 GiB (52 resident layers). The local chat API matched the first four tokens’ rendered output and prompt counts for the 128 and 32 pixel icons separately and together. The counts were 175, 160 and 178 respectively.

The SSD vision test used a 1 GiB encoder budget and checked 150 block reads across three icon sizes. The maximum absolute difference against the packed resident encoder was below `1e-5` for every image. The CLI rejected a 0.125 GiB image budget before loading weight payloads. A 28 GiB run matched the previous 47-token answer through EOS.

With automatic placement and a 768-token server context, the 8 GiB plan streamed 50 vision blocks and 38 of 52 decoder layers. The 20 GiB plan streamed only the vision blocks and returned `PM` after 47 generated tokens. The 28 GiB plan kept both stacks resident. The 8 and 28 GiB servers matched the prompt counts and rendered four-token response prefixes on each of the three image requests. Budgets here are planner inputs. These checks did not measure peak memory or throughput.

For video, the CLI read `PM` from four copies of the 128×128 icon at 2 fps and stopped at EOS after 48 generated tokens. With the same clip, the server returned identical messages under 20 and 28 GiB placement budgets for each of three prompts. Video alone used 216 prompt tokens. Video followed by the still image and the reverse order each used 234. All six replies read `PM`. These checks cover media routing and placement. A separate four-frame CLI check used two red frames followed by two blue frames at 2 fps. After one Metal command buffer was discarded during GPU recovery, a fresh run reported red then blue. Reversing the frames reversed the answer. Long clips and more complex motion remain untested.

A 48-frame input at 24 fps invoked the RGB decoder for indices 0, 15, 31 and 47. The regression fixture checks that downsizing before queueing preserves patch values exactly. Mixed, adjacent and media-only placeholder spans matched the previous full-prompt embedding lookup on a tiny decoder. On the 30B checkpoint, the previous resident server and the updated 20 and 28 GiB servers matched complete response messages and token counts for the four-frame icon clip and for a 48-frame icon clip followed by a still image. These checks measure correctness only.

The serial Glimmer CLI now checks prompt IDs, context and automatic decoder placement before loading vision weights. The placement check reserves F32 feature and merged prompt storage and includes KV capacity. A fixture with missing tower weights reports decoder capacity first. Multi-pair batches stage RGB8 together before device normalization. A 34-frame, 448×448 fixture produced batches of 4,096 and 256 merged tokens. In either order with a still, the two-layer streamed tower read six blocks and matched independently encoded features within 2e-5 maximum absolute error. These checks bound the encoder batch, while retained features still grow with the prompt.

The discarded command buffer exposed a panic during token readback. Shared pipelined generation now checks each asynchronous submission and token read. A regression test injects a bridge error after the first token to check that generation returns an error without emitting a placeholder token. This does not recover lost GPU state.

To reproduce the packed feature check, use a local checkpoint and a Python environment with PyTorch, Transformers, Pillow and safetensors.

```sh
export PMETAL_GLIMMER_CHECKPOINT=/path/to/Muse-Glimmer-1.5-30B-MLX-4bit
export PMETAL_GLIMMER_REFERENCE="$(mktemp -d)/reference.safetensors"
python3 scripts/glimmer_packed_reference.py "$PMETAL_GLIMMER_CHECKPOINT" "$PMETAL_GLIMMER_REFERENCE"
cargo test --locked --profile ci -p pmetal-models --lib glimmer_vision:: -- --include-ignored --nocapture
```

### Dense decoder streaming

Small Llama, Mistral, Qwen2 and Qwen3 fixtures matched resident logits across cached prefill, single-token decoding and a two-token continuation with zero or two resident layers out of three. The released `mlx-community/Qwen3-0.6B-4bit` checkpoint matched across all 1,215,488 cached logits in each of two configurations with zero or fourteen resident layers out of 28. These are correctness checks. Peak memory and throughput remain unmeasured.

On that same Qwen3 checkpoint, automatic placement kept all 28 layers resident on the device budget. A 0.25 GiB planning budget kept 10 layers for an 88-token cache and five for a 256-token server cache. The eight generated CLI token IDs and both local chat API replies matched resident inference. A 0.05 GiB budget returned a capacity error before inference. These figures describe the planner, not measured process memory.

A separate continuous-batching check reserved two 256-token slots and a 16 MiB RAM prefix cache under a 0.38 GiB budget. Ten layers stayed resident. Both concurrent replies matched resident `--cb-exact` decoding. One reply differed in the first comparison to default resident batching. A repeat matched both replies. Streamed models decode per request while a resident model can use fused batching.

A fixed-token replay on the M4 Max used `mlx-community/Qwen3-0.6B-4bit` revision `73e3e38d981303bc594367cd910ea6eb48349da8`. Two unequal prompts ran through 36 steps with alternating active rows and 60 outputs. Serial decoding with ten resident layers matched resident decoding within 1e-5. Dispatching each request individually through the fused cache matched resident logits exactly. Before the fix, joint dispatch reached a maximum absolute difference of 0.4375. At zero-based step 15, request 0 chose token 23 instead of 24, with a serial score gap of 0.125. Swapping and reusing slots reproduced the same change.

The first measured difference was in the layer 0 query projection (2.38e-7). Attention matched when given identical inputs in the probed calls. Affine quantized linear layers and tied output heads now broadcast a singleton weight batch during single-token batched inference. This keeps MLX from flattening independent requests into the matrix row dimension. All 240 output vectors matched serial logits exactly across four runs (joint, swapped, reused and individually dispatched). The replay now requires exact equality. The exact schedule of the original HTTP run and the throughput impact remain unverified.

A loopback HTTP test on the same packed checkpoint passed five consecutive runs. A one-entry RAM cache restored three of four tokens on a retry and all four on an extension. Two unrelated SSE requests evicted the prefix and occupied both slots. The test observed a third request queued through `/v1/metrics`, disconnected the first stream and compared the queued request's 24-token completion with its cold solo result. Text, finish reason and returned log probabilities matched exactly. Disconnecting the second stream left zero active and queued requests. Retrying then reproduced the warm result.

```sh
PMETAL_DENSE_CHECKPOINT=/path/to/Qwen3-0.6B-4bit cargo test --locked --profile ci -p pmetal-models --lib qwen3_fused_checkpoint_replay -- --ignored --nocapture --test-threads=1
PMETAL_BATCH_CHECKPOINT=/path/to/Qwen3-0.6B-4bit cargo test --locked --profile ci -p pmetal-serve --test integration -- batching_real_weights::packed_qwen3_http --ignored --test-threads=1
```

On `lmstudio-community/Muse-Glimmer-1.5-30B-MLX-4bit`, streaming all 52 text layers or keeping the first 26 resident matched resident inference exactly across 1,616,384 cached logits per configuration. The sequence included a four-token prefill, two single-token steps and a two-token continuation. The same test also checks an uncached forward. Automatic placement kept 17 layers at 8 GiB and all 52 at 28 GiB in both the CLI and a local server with a 256-token context. The first three greedy CLI token IDs and the four-token chat prefixes matched between budgets. These short generations check placement consistency only.

To reproduce with a local checkpoint, set `PMETAL_DENSE_CHECKPOINT` to its directory and run `cargo test --locked --profile ci -p pmetal-models --lib dense_stream_real_checkpoint -- --ignored --nocapture`.

### Direct SSD expert streaming

The shared MoE offload path can read projections and quantization sidecars directly from indexed safetensors shards. The loader filters routed tensors before copying resident weights to MLX. The reader resolves byte ranges at attachment, then reads selected experts into the existing bounded slabs.

The local `lmstudio-community/Qwen4-35B-A3B-MLX-4bit` and `8bit` checkpoints each produced an exact match to resident inference on all 993,280 logits for input IDs `[7, 10, 13, 19]`. These checks cover one uncached forward pass per model. To reproduce, set `PMETAL_STREAM_CHECKPOINT` to the local checkpoint directory and run `cargo test --locked --profile ci -p pmetal-models --lib direct_stream_real_checkpoint -- --ignored --nocapture`.

Automatic placement also matched all 993,280 resident logits on each checkpoint. To include this check in the same test, set `PMETAL_STREAM_BUDGET_GIB=8` for 4-bit or `PMETAL_STREAM_BUDGET_GIB=12` for 8-bit. The test requires actual expert reads. On the 4-bit checkpoint, `infer --auto-layers` generated identical first five greedy token IDs at 8 GiB (streamed experts) and 28 GiB (resident experts). Both streamed the n-gram tables. The chat API returned `4` for “What is 2 + 2? Reply with just the digit.” with thinking disabled at both budgets. The budgets guide the planner. Peak memory was not measured.

A 32-expert Qwen3 MoE fixture exercises the automatic split across prefill and two cached steps. It also checks that increasing the number of active sequences can make a budget infeasible.

Small BF16 fixtures matched resident output exactly for DeepSeek, Gemma 4 MoE, Granite MoE, Inkling 2, Llama 4, MiniCPM5 MoE, Nemotron H MoE and Qwen3 MoE. The Qwen3.5 hybrid fixture also matched across prefill and cached steps. Separate projection tests compare six MLX quantization modes with resident matrix multiplication using weights and sidecars in different shards. These checks do not establish throughput or full-checkpoint coverage across every architecture.

### Sequential cache coverage

The CLI, in-process generation, single-request serving, continuous per-slot decoding, prompt lookup and linear DFlash verification use `DynamicModel::decode_cache_config` for Muse Glimmer, GPT-OSS and Gemma 4. Each update retains the local history needed to rewind the whole most recent append. A prefix hit requiring a deeper rewind can fall back to fresh prefill. Fused and block-paged caches require uniform full history. The unrestricted Rust `create_cache` API and disaggregated transfers keep full history. Glimmer uses linear verification when tree verification is requested because a local band over adjacent tree rows can include siblings at the same logical depth.

Gemma 4 shared layers read the entire most recent source chunk, including the preceding window needed by its earliest query. Cache sizing accounts for local and global KV geometry and skips layers sharing another layer’s keys. Admission charges the cost before local eviction begins. Disk fingerprints record heterogeneous geometry, and TurboQuant shares rotation tables per pair of key and value widths. The CLI keeps full history for external Gemma assistants. The speculator keeps it when the assistant needs a larger window than its target.

Small-model tests compare full-history logits against bounded logits across partial and complete verification-block rejection on all three architectures, including a shared-KV Gemma 4. A GPT-OSS server test compares batched token IDs and log probabilities against single requests through slot reuse. These tests do not qualify real-weight DFlash pairs or long-context throughput.

On the local 30B 4-bit checkpoint, a [2,325-token prompt](muse-glimmer-window.json) crossed the window. Full-history and bounded caches matched every prompt ID and all 48 greedy continuation IDs before the length stop. With `--pld --pld-draft-tokens 6`, prompt lookup accepted five of 14 draft tokens and produced two corrections. All 48 output IDs matched full history again. All three visible replies were empty because reasoning had yet to finish. The runs overlapped builds and were used only to check correctness. The prompt was `" red blue green yellow" * 540 + " What is 2+3? Reply with just the number."` with temperature zero, repetition penalty one and thinking hidden.

The [Glimmer comparison](muse-glimmer-continuations.json) matched all 484 prompt IDs and 288 generated IDs. Each run reached its token limit. An [extended arithmetic run](muse-glimmer-eos.json) with a 512-token budget matched all 109 generated IDs and the EOS stop reason. The trace omits the terminating ID. The template inserts the current date so the prompt hashes depend on the day. The run used 2026-12-26, Transformers 5.25.1 and full prompt prefill.

```sh
python scripts/check_mlx_continuations.py --model "$model" --pmetal target/sweep/pmetal --max-tokens 96 \
  --prompt 'What is two plus three? Reply with just the number.' \
  --prompt 'Name three planets and their moons.' \
  --prompt 'Write a Python function for a moving average.'
```

Dense LFM2 shares the hybrid convolution and attention stack with LFM2 MoE. It normalizes the SwiGLU width once and disables routing. On `mlx-community/LFM2.5-1.2B-Instruct-4bit` at `dee2f8a2786e6648bb644a7ca40652842490034b`, the loader retained all 93 packed projections. The [greedy continuation check](lfm25-continuations.json) matched prompt IDs, 145 generated IDs and stop reasons across four prompts with MLX-LM 0.32.2, MLX 0.33.0 and Transformers 5.25.1. Dense adapter training and VL remain unsupported.

Both runs prefilled the full prompt in one call and used stop IDs 2 and 7. Splitting off the final prompt token changed MLX-LM's own first choice on the planets prompt. BF16 logits tied at 20.375 with split prefill. Full prefill gave 20.25 and 20.375. This limits the comparison to the stated prefill policy. The script loads both models concurrently and requires memory for both.

```sh
cargo build --profile sweep --locked -p pmetal --bin pmetal
python scripts/check_mlx_continuations.py --model "$model" --pmetal target/sweep/pmetal --extra-stop-id 2 \
  --prompt 'Name three planets and their moons.' \
  --prompt 'What is two plus three? Reply with just the number.' \
  --prompt 'Write a Python function for a moving average.' \
  --prompt 'Describe the seasons on Earth.'
```

The local LM Studio Qwen4-35B-A3B MLX 4-bit and 8-bit checkpoints each kept 766 projections and tables packed. With `--no-thinking --temperature 0 --repetition-penalty 1 --max-tokens 64`, both produced identical prompt IDs, 31 generated IDs and EOS for “Write the first ten Fibonacci numbers starting at 0, separated by commas. Output only the numbers.” Both returned `0, 1, 1, 2, 3, 5, 8, 13, 21, 34`. This checks a short cached continuation. Independent reference logits, long contexts, multimodal execution and controlled throughput remain open.

During concurrent compilation and model comparison the Gemma 4 memory check exceeded its threshold. Chunked prefill peaked at 1,413,004,792 bytes against 2,709,034,444 for the whole prompt. The individual repeat measured 207,732,220 against 2,637,731,272 bytes. The full model integration binary then passed in isolation with one test thread. Keep this test isolated for reproducibility. The source of the variance remains unresolved.

This pass ran 199 core, 608 model and 220 data unit tests, 23 core integration tests, 10 runtime attention tests, 378 model integration tests (44 ignored), and a separate 11-test architecture and config selection including the opt-in real config matrix. The selection overlaps the regular integration suite. Workspace Clippy passed with all features and targets and warnings denied.

## Changes and migration

| Area | Implemented in this checkout | Remaining acceptance work |
|---|---|---|
| Benchmark evidence | Performance v3 retains warm-ups, timed trials, IDs, stop reasons, settings, engine versions and phase times. Qualification requires snapshot fingerprints, six complete ABBA blocks, paired sign intervals and deterministic parity. Quality replay derives KL, argmax agreement, target margin and exact retrieval from hashed JSONL. | Sign and independently reproduce runs. Pin benchmark datasets, sample sizes and tokenization. Add stochastic task evaluations, sustained thermal and energy data. |
| Planner | The core resolver handles aliases and nested configs. Invalid shapes and unrepresentable model sizes fail early. Explicit overrides are priced before the automatic plan runs. The effective plan is logged as JSON. Unsupported checkpointing and unavailable streaming fail closed under auto-fit. | Calibrate estimates by device and workload. Extend the execution contract to every backend, CLI preview and client. Validate estimated components against device counters. |
| Data and resume | P99 chooses a preferred packing width. Longer samples can occupy their own rows up to the explicit cap. Packing reports original, excluded, retained and supervised tokens. GPU training through the shared orchestration path checks ordered examples, labels, images, tokenizer, weights, settings and loader topology before applying a checkpoint. | Report per-split accounting on every loader. Complete exact RNG, adaptive-controller and distributed recovery, and exercise interrupted writes across all training modes. |
| Distillation and policy training | Offline CLI caches bind teacher and tokenizer files, ordered data, context and temperature. Missing sequence IDs are checked. Hybrid policy rollouts expand recurrent tensors alongside KV or clone them per trajectory. KV-only prefix reuse is disabled for hybrid policies. | Cross-check sparse loss and teacher targets against independent references. Test additional hybrids, quantized policies and heterogeneous reward workloads. |
| Serving | Continuous batching carries per-request cache salts, isolates reloaded adapters by revision, bounds unread events and retires stalled streams. A group can share the active adapter. Switching weights requires a drained pump. Qwen3Next can group recurrent work while preserving separate attention offsets. | Independent per-slot adapter execution, weighted tenant fairness, total socket buffer limits and real-client tail latency under sustained mixed load. |
| Memory and storage | Demand no longer waits for a late prediction. Counters separate requested, late and served logical bytes. A late cancellation can still duplicate physical reads already in progress. Native Qwen prefill has a profiling control. | Compare cold and warm large-MoE runs on internal and external storage. Measure physical I/O, faults and pressure before selecting adaptive deadlines. |
| Packaging and release | Default facade builds omit dashboard, media and distributed features. Lean serving has a separate build check. Plugin discovery and scaffolding require an experimental feature. CI checks individual libraries and feature graphs. Production tags require main CI on the same commit and signing credentials. | Run release automation against a real tag, verify notarized artifacts on a clean Mac and test each external SDK install. No release or publishing job was run locally. |

Use `--features product` for the installer configuration. Use `--no-default-features --features serve` for a text server. For optional media routes choose the corresponding Cargo features. The standalone server crate retains its own defaults.

**Existing runs.** Preserve original checkpoints and caches. A strict GPU resume or offline teacher cache lacking the new input identities cannot establish compatibility. Start a new run or select a fresh cache directory. Lower-level APIs can still read older formats. Hashing weights adds startup I/O. Use an immutable local directory per checkpoint and one writer per teacher cache. The trainer includes indexed safetensors shards, split GGUF files and recognized tokenizer, configuration and template sidecars. Custom external assets still need separate provenance. The new metadata fields can require changes in downstream Rust struct literals.

## Follow-up diligence

- The LoRA checkpoint manager stages files together and verifies payload digests before loading. It exchanges existing directories atomically on supported Apple, Linux and Android filesystems. Replacing a generation requires a second copy during the write. The latest marker and best snapshot are separate publications. Use one writer. Retention protects the latest step even after a rewind and skips legacy directories or directories with unrelated files. Digests detect corruption and provide no producer authentication.
- Streamed LoRA validates dense decoder geometry, projection and head layouts, consumes pending reads before requesting the next layer, and applies token-weighted gradients with the shared optimizer, clipping and schedule. Its budget includes the two layer slabs, non-layer weights, boundaries, logits, gradients and optimizer. A small safetensors fixture exercises a restart after four of five microbatches with accumulation two. It compares every exported tensor and rejects changed training data. Large-model residency, performance and parity across supported families remain unmeasured.
- Distillation binds resume to both models, data and settings. Cache reopening checks the requested encoding, restores sampling temperature and recovers the vocabulary and sequence high-water mark from a committed shard after interrupted metadata publication. CLI validation checks for missing IDs. The benchmark collector also fingerprints nested indexed weights and tokenizer and template assets.
- Anthropic Messages now uses the same prefix-cache isolation as other generation endpoints. Synchronous batch submission errors propagate before HTTP streaming starts. Later scheduler errors remain stream events. Plugin example parsing follows the feature flag.

## Additional acceptance checks

- **Serving.** The batch queue reserves capacity before the request enters the model thread and returns HTTP 429 on saturation. A permit follows the request until prefill or cancellation. The model thread offers a scheduler step after at most 16 jobs. The default event window prices alternative vectors separately. TTFT includes mailbox delay. The [conformance ledger](../conformance-ledger.md) links the byte-token SSE and cross-API cache tests.
- **Training.** Effective plans now rebuild their explanations and memory breakdown after overrides. Failed validation clears stale fit decisions. Both the collector and trainer skip unindexed macOS AppleDouble metadata, which otherwise prevented replay on an external volume.
- **Checkpoint continuation.** A tiny GPT-OSS run restored all weights, AdamW buffers and counters exactly after ten updates. The restored and uninterrupted runs then trained on a fresh batch and the original batch. The test checks every weight, optimizer tensor and loss within 1e-6 and requires identical counters after both updates.
- **Adapter interchange.** [The bidirectional PEFT check](../../scripts/check_peft_interop.py) uses a seeded float32 two-layer Llama. Maximum logit differences against PEFT 0.22.0 were 2.09e-7 for LoRA, 3.28e-7 for rsLoRA and 4.47e-7 for DoRA. Python reproduced the original logits exactly after PMetal saved each adapter. Run `uv run --python 3.12 scripts/check_peft_interop.py`.
- **Export.** [A seeded two-layer Llama](../../scripts/check_exports.py) trained for three steps with rank 4 on q and v projections. PEFT 0.22.0 active and merged logits matched explicit scaled matrix updates. llama.cpp build 12977 loaded the Q8_0 GGUF on CPU and matched Transformers 4.57.6 on tokenization and greedy IDs 230, 16, 115 and 194. This covers one dense layout and one output format.
- **Python.** Async job iteration, waiting, context management and close use the existing supervisor. A development abi3 wheel installed into a fresh Python 3.12 environment outside the checkout passed 44 job, error and threading checks with four skips. This used a separate CLI and a shared MLX library from the build tree. Distribution still needs clean-machine checks.
- **Job integrity.** Opt into [durable outcome records](../../crates/pmetal-supervisor/README.md#optional-job-history) with `PMETAL_JOB_HISTORY`. Pending means the outcome is unknown. A write failure is visible independently of process exit. Cancellation and completion consult the same state. MCP marks job launches as non-idempotent and reports overwrite risks for output-producing tools and opaque external calls.
- **Runtime.** A final partial KV allocation chunk now saturates at the signed dimension limit without overflowing or rounding below the requested capacity.

## SSD prompt comparisons

The public timing receipts use generic SSD volume names. The original digests were verified before redaction, then recomputed for the public files. Measurements and generated token IDs are unchanged.

The [prefill script](../../scripts/check_qwen_prefill.py) staged a temporary copy of
`mlx-community/Qwen3.5-0.8B-4bit` revision `da28692b5f139cb0ec58a356b437486b7dac7462`
on the test SSD. The source and copy had matching fingerprints. Each row uses six ABBA
blocks after one warm-up per engine. Both engines received identical prompt IDs.
The prompt requests one word with repeated filler. Both emitted token 21680 and
stopped at EOS. The timings in milliseconds are medians of 12 measurements per
engine. TTFT excludes model loading. Wall time includes process startup, loading,
sampling and exit. The interval is the sign interval for the median paired TTFT
ratio (MLX-LM divided by PMetal). A ratio above one favors PMetal.

| Python MLX | Prompt tokens and raw receipt | MLX-LM TTFT | PMetal TTFT | Paired interval | MLX-LM wall | PMetal wall |
|---|---|---:|---:|---:|---:|---:|
| 0.32.5 | [512](qwen35-prefill-512.json.gz) | 86.3 | 58.6 | 1.417–1.480 | 1400.9 | 430.3 |
| 0.32.5 | [4096](qwen35-prefill-4096.json.gz) | 432.7 | 460.8 | 0.923–0.953 | 1771.1 | 832.6 |
| 0.32.5 | [16384](qwen35-prefill-16384.json.gz) | 2209.6 | 2699.7 | 0.813–0.820 | 3616.9 | 3114.7 |
| 0.33.0 | [512](mlx-033/qwen35-prefill-512.json.gz) | 86.8 | 60.6 | 1.366–1.497 | 1389.5 | 424.1 |
| 0.33.0 | [4096](mlx-033/qwen35-prefill-4096.json.gz) | 449.4 | 467.6 | 0.944–0.968 | 1818.6 | 852.2 |
| 0.33.0 | [16384](mlx-033/qwen35-prefill-16384.json.gz) | 2197.4 | 2462.5 | 0.885–0.893 | 3576.0 | 2865.1 |

The version-matched medians favor PMetal for 512-token TTFT by 30.2%.
PMetal took 4.0% longer at 4096 and 12.1% longer at 16384. Every paired
block agreed on the direction at each length. Startup dominates the short
commands. Wall-time qualification alone does not close the prefill gap.

PMetal used the optimized sweep binary built from a modified checkout and its
pinned MLX 0.33.0. MLX-LM was 0.32.2 for both comparisons. The repeat changed
the Python MLX and mlx-metal packages and added host sampling. Before each
process, the collector slept 1.25 seconds and checked CPU, GPU and pressure
up to five times. The targets were 250% aggregate CPU (2.5 cores), 30% GPU
and normal memory pressure. No timed trials were removed. The last samples before the 72 measured
commands ranged from 10% to 23% GPU, with normal pressure and aggregate
CPU below 200%. The machine was on AC with about 9 GB of existing swap
usage, unchanged at the measurement boundaries. Sampling between
processes cannot exclude interference inside a measurement or establish its
cause. The two matrices use different protocols and should remain separate.
Use the matched version for decisions. The single-token answer cannot
establish sustained decode speed or model quality.

A [16K chunk sweep](m4-max-16k-chunks.csv) replayed the same prompt and
checked the input and output IDs, stop reason and sampling settings. Trial
zero warmed up the model path. Two trials per size in mirrored order averaged
2,528, 2,491, 2,503, 2,552 and 2,594 ms for 512, 1024, 2048, 4096 and
8192 tokens respectively. The 12 ms difference between 1024 and 2048 is
smaller than the variation across repeats. Keep the 2048 default. The sweep
does not identify the bottleneck.

## Qwen3.5 convolution history and recurrent prefill

For non-replay chunks of at least 64 tokens the native Qwen GDN path gathers
the final convolution rows and schedules them with the current graph. A slice
kept the whole input alive per layer. Replay still needs the whole sequence.
The standard recurrence remains the default. Set `PMETAL_PACKED_GDN=1` to
use four lanes per 128-wide row on eligible Metal prefill calls with FP32
state and scalar FP32 gates. Set `PMETAL_REUSE_PREFILL_CACHE=1` separately
to retain reusable MLX buffers between intermediate passes of the shared
chunked prefill path. The allocator limit still applies. Unset the variables
to disable them. Both are read by presence on first use.

The [exploratory sweep](m4-max-conv-history.csv) used the same 4-bit checkpoint
and a development build with independently switchable history compaction.
Each block used `infer --benchmark --benchmark-prompt-tokens 4096 --max-tokens 128 --benchmark-iters 3`
with one warm-up. The allocator peak fell from 2.069 GB to 1.617 GB in
every compact block, including with both switches enabled. This metric
excludes memory outside the allocator. Baseline prompt throughput drifted
from 8,268 to 7,501 tokens/s. The sweep cannot establish a speedup.
An earlier run overlapped another build and is excluded from timing claims.

A [separate 4K comparison](m4-max-conv-history.json.gz) ran six ABBA blocks
after compilation finished. A was the previous sweep binary. B used compact
history by default with both experimental switches unset. Each binary came
from a modified checkout. The receipt records both executable hashes. All 26
launches met the CPU, GPU and memory checks before starting. Median process
wall time went from 849.7 to 838.9 ms. The paired wall ratio interval was
1.005–1.024. Median first-token time went from 466.9 to 462.6 ms, with a
paired ratio interval of 0.996–1.026. That interval includes 1. The result
supports a memory saving and leaves the first-token speed question open.

The [continuation check](m4-max-qwen-continuations.json) matched every
prompt ID, sampling setting, stop reason and generated ID against the old
binary at 141, 2,061, 4,111 and 16,401 prompt tokens. Each of four switch
combinations generated 64 tokens per case. The packed kernel also matched
the standard Metal kernel bit for bit on synthetic output and recurrent
state tests with FP32, FP16 and BF16 inputs. This establishes parity with
the previous implementation on these cases only.

```sh
python3 scripts/check_qwen_continuations.py --model "$MODEL" --baseline-pmetal "$OLD" --pmetal target/sweep/pmetal
python3 scripts/perf_receipt.py --qualify docs/audits/m4-max-conv-history.json.gz
```

## Cached attention and intermediate prompt chunks

Qwen native inference now evaluates the cache alone between prefill chunks.
Dropping the intermediate hidden output lets MLX skip work after the last
layer's cache writes, including the final feed-forward network. The last
chunk keeps the original logits and sampler path. The sampler sees all
prompt IDs. Intermediate state evaluation preserves spare KV capacity.
TurboQuant still processes the full prompt together. The Qwen path in
`infer --benchmark` calls the same first-token function as inference.

The second change targets the MLX 0.33 fallback for rectangular causal
attention. On GPUs without NAX, Qwen's cached, dense FP16 and BF16
grouped-query attention with 256-wide heads and at least 128 queries uses
a compiled causal mask and NaN cleanup. Every row sees a key, so it skips
the fully masked row check. The first chunk, speculative tree masks,
quantized caches and single-token decode keep their previous dispatch.
This path still materializes attention scores. Recheck the dispatch when
upgrading MLX or targeting another Apple GPU.

The [attention-only 16K experiment](qwen-cached/attention-only-16384.json.gz)
measured 2,436.6 ms for PMetal and 2,278.1 ms for MLX-LM, with a paired
first-token ratio interval of 0.928–0.942. Only this length completed for
the intermediate binary. The [continuation check](qwen-cached/continuations.json)
compares the combined build with the preceding convolution-history build.
All four combinations of packed GDN and allocator reuse matched all 64
greedy IDs at each of the four prompt lengths. The 24 Qwen3.5 integration
tests also passed, including the Transformers fixtures, forked prefix and
8-bit KV cache. A separate attention test checks the causal diagonal with
a known probability and compares strided cached attention bit for bit with
MLX across the 4,096-key boundary.

The combined build used the same checkpoint, six ABBA blocks per length,
MLX-LM 0.32.2 and MLX 0.33.0. Packed GDN and allocator reuse were unset.
Each row summarizes 12 timed samples per engine after warm-ups. Times are
medians in milliseconds. Intervals are for paired MLX-LM/PMetal TTFT ratios.

| Prompt tokens and receipt | MLX-LM TTFT | PMetal TTFT | Paired interval | MLX-LM wall | PMetal wall |
|---|---:|---:|---:|---:|---:|
| [4096](qwen-cached/qwen35-prefill-4096.json.gz) | 456.6 | 461.0 | 0.981–1.002 | 1814.6 | 841.3 |
| [16384](qwen-cached/qwen35-prefill-16384.json.gz) | 2241.6 | 2247.7 | 0.983–1.003 | 3631.6 | 2660.9 |

Both first-token intervals include 1. PMetal's medians were 1.0% and 0.3%
slower respectively. Both wall-time comparisons qualified. The one-word
answer and process startup make wall time unsuitable for predicting
sustained throughput. These runs are separate from the earlier matrices.
The change in relative latency across runs does not isolate either optimization.

A separate [allocator sweep](qwen-cached/allocator.csv) ran the previous
and combined PMetal binaries identified in the continuation report in ABBA
order. Each block used one warm-up followed by three timed trials with
`infer --benchmark --benchmark-prompt-tokens 16384 --max-tokens 128 --benchmark-iters 3`.
The reported peak was 3.225 GB for every baseline trial and 2.355 GB for
every candidate trial, a 27.0% reduction. This measures MLX allocator usage
on a synthetic prompt. System memory and swap are outside that counter.
Baseline throughput drifted between blocks, so use this sweep for memory only.

## M4 Max evidence

The [collector smoke test](m4-max-collector-smoke.json) used a public one-word prompt, eight generated tokens, the same local Qwen3.5-0.8B-4bit snapshot, and MLX-LM 0.32.2. The collector rejected the original comparison because the engines had different end-token sets. Adding token 248044 to MLX-LM aligned termination behavior. All fourteen calls agreed, including the two warm-ups. This tests the collector. Process startup dominates, the MLX revisions differed, other builds were running and the receipt identifies the base commit of a modified checkout. Exclude this result from speed claims. [Reproduction and evidence formats](../benchmarks.md) cover both validators.

[Twenty-four prefill trials](m4-max-prefill-chunks.csv) used 4,096 prompt tokens and 128 generated tokens. The order was 2048, 1024, 512, 4096, 4096, 512, 1024, 2048 with three timed trials per block. Reported allocator peaks were 2.069, 1.769, 1.481 and 2.234 GB at chunk sizes 2048, 1024, 512 and 4096 respectively. Throughput drifted. Keep the default 2048. For profiling, set `PMETAL_QWEN_PREFILL_CHUNK` to a power of two from 128 to 8192. TurboQuant keeps whole-prompt prefill. Chunking can change rounding.

**Grouped decode remains experimental.** A real-weight comparison exposed a 0.0502 log-probability discrepancy with grouping. The final dispatch keeps sampled and scored requests serial on this hybrid path. All nine scored or sampled requests then matched the serial reference exactly. The grouped test covers the first four greedy tokens on six prompts. Near-ties on longer generations remain possible. Use `--cb-exact` for exact execution.

The training checkpoint was `unsloth/Qwen3.5-0.8B` at `cb9632e46f3232cffd569f81efa81dfceddb2c48`. DAPO and GSPO initially failed on missing recurrent state. Each subsequently completed 12 optimizer steps with finite losses and changed adapter parameters compared by name. This is a training smoke test using Unsloth-hosted weights. It gives no comparison with Unsloth's training engine.

## Streaming reply decoding

The serving decoder now retains only pending tokens and the previous emission needed by contextual decoders. A standalone legacy ByteLevel decoder or a canonical byte-level BPE can release all confirmed tokens and decode only the pending bytes. The decoder still waits on a trailing replacement character until more input or EOF. Runs without a confirmed emission can still grow the pending queue.

For 30,000 single-byte ASCII tokens the byte path performs one tokenizer decode per push and retains zero token IDs after each emission. The previous loop decoded both the prefix and window per push and retained all 30,000 IDs. This describes the SSE decoder alone. For HTTP choices the assembler owns text stops, so a match inside reasoning cannot end the answer. Control-token IDs still stop generation in the engine. Prompt IDs are borrowed during channel initialization. Dropping the receiver cancels production when the assembler confirms a stop. A slow consumer can leave tokens queued before cancellation.

Direct engine requests still use suffix semantics. The GPU, speculative and continuous paths retain at most twice the decode width (longest stop in bytes plus four tokens) for that check. With no text stops the window allocates no token storage. Completion counts are independent of the window.

The assembler passes owned text through the stop filter and skips payload storage for absent logprobs. The [offline allocation check](../../challenges/stream-stop/README.md) measured 4,757 versus 997 requested bytes across its fixed filter workload in each of three local pairs. End-to-end latency and peak memory remain unmeasured.

## Serving cancellation and remote prefill

Single-request GPU and ANE generation previously retried a full event queue for up to 250 ms per send. The producer now reserves a terminal slot and stops on overflow. [Queue limits](../cli/serve.md#slow-streaming-clients) account for requested alternatives and prompt scoring. A closed queue skips work before dispatch. Cancellation during remote prefill drops the network read and is checked again before installing the prefix.

Distributed decode requires a matching request, model, start position, standard KV layout, F32 source format, compatible codec and explicit completion. All cache-owning layers must appear exactly once. The receiver verifies local geometry, payload sizes and INT8 scales before MLX conversion. Key and value widths may differ. Installation consumes frames and reuses one F32 scratch buffer. The receiver still buffers the complete wire transfer before installation. This path does not support recurrent state or sparse warmup.

## Local 0.10.0 distribution checks

On the M4 Max, the arm64 product CLI archive passed `packaging/smoke.sh`
with an empty home. The installed abi3 wheel passed
`python -I packaging/smoke-wheel.py <extracted-cli-directory>` under
CPython 3.11 through 3.15. Both the extension and the CLI selected the
single packaged `_bin/mlx.metallib`. The smoke check compares the CLI and
library byte for byte with the extracted release and checks Mach-O dependencies.
Six runtime tests covered library selection and cache integrity, including
a stale file with a valid header and the right length.

The installed Python 3.11 suite passed 330 tests with warnings treated as
errors. Six tests required test hooks, network access, a host without an MLX
device or free-threaded Python. The run used the bundled CLI and
`mlx-community/Qwen3-0.6B-4bit` at
`73e3e38d981303bc594367cd910ea6eb48349da8` for real-model tests.
Explicit zero resident layers streamed the checkpoint with greedy output
matching resident inference. A separate tiny-model test compared CLI and
Python Q4 output. The Rust integration test also checked that quantization
converted layers and reduced weight bytes. All 23 selected runner tests,
seven CLI inference tests and eight Rust binding tests passed.

On CPython 3.14t with the GIL disabled, 327 tests passed, including the six
threading tests. Five required other environments and four type-checking
tests were deselected. The relocated desktop app passed
`packaging/smoke-app.sh` with Epichord 0.2.0. Its CLI and Metal library
matched the archive byte for byte. These checks used one development Mac,
an unsigned app with Tauri binary patching disabled and no interactive UI.
Repeat on a clean Mac with signed, notarized artifacts before release.

## Local verification

- The combined data, trainer and serving run passed 1,052 tests, with 33 opt-in tests ignored. The distillation suite separately passed 181 including doctests. The focused rollout run passed 62 tests, some overlapping the trainer suite.
- The local checkpoint script passed two default serving checks, three opt-in serving checks and both real policy training tests. The serving runs share cases. No concurrent throughput target was inferred from correctness tests.
- A complete product workspace rerun excluding `pmetal-py` passed 5,691 tests, with 156 ignored. Later changes were checked separately. The trainer library passed all 345 tests and serving passed 252 unit tests. The byte-token SSE integration and the queue overflow test passed. Counts overlap.
- The updated serving suite passed 249 unit tests, seven conformance checks and 119 integration tests including cross-API prefix isolation. Twenty opt-in integration cases were ignored. Updated distillation passed 118 unit tests and 57 integration tests.
- After making the job history flag explicit in every response, the combined MCP and supervisor rerun passed 172 tests including doctests. Four runtime cache capacity checks passed, including rounding near the signed dimension limit. All six compressed receipts passed replay.
- All 28 Python regressions, both receipt self-tests, Rust formatting, all-feature workspace Clippy, Rust documentation with warnings denied, workflow linting and shell linting of the new hardware script passed.

## Reproduction

Set `PMETAL_BATCH_HYBRID_CHECKPOINT` to a local Qwen3.5 text checkpoint and `PMETAL_GRPO_MODEL` to a trainable snapshot. The physical checks use local files only.

```sh
python3 scripts/check-independent-crates.py
cargo test --locked --workspace --exclude pmetal-py --features pmetal/product --profile ci --no-fail-fast -- --test-threads=1
cargo test --locked -p pmetal --features product,experimental-plugins --bin pmetal --profile ci -- cli::doc_examples
cargo test --locked -p pmetal-trainer --all-features --profile ci --lib -- --test-threads=1
cargo clippy --locked --workspace --all-targets --all-features --profile ci -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --locked --workspace --exclude pmetal-py --no-deps --profile ci
python3 -m unittest discover -s scripts -p 'test_*.py'
python3 scripts/perf_receipt.py --verify docs/audits/m4-max-collector-smoke.json
python3 scripts/perf_receipt.py --qualify docs/audits/mlx-033/qwen35-prefill-4096.json.gz
cargo test --locked --profile ci -p pmetal-data -p pmetal-trainer -p pmetal-serve --lib --test integration --test conformance_ledger -- --test-threads=1
cargo test --locked --profile ci -p pmetal-distill
cargo test --locked --profile ci -p pmetal-models -p pmetal-trainer --lib -- rl_generation:: rollout:: grpo:: expert_prefetch expert_offload
cargo test --locked --profile ci -p pmetal-models --test integration -- hybrid_sequences::
scripts/check-hybrid-models.sh
```

## Remaining crate work

All 24 workspace libraries have a separate default-feature build check. The GUI has a separate Cargo workspace. Compilation establishes buildability only. The [crate scorecard](apple-silicon-0.9.2.md#crate-by-crate-investment-decisions) remains open wherever its independent quality test lacks evidence.

- **Core, derive and Hub** still need shared versioned schemas, compiler diagnostics and immutable acquisition across clients. **Metal, runtime, models and cache** still need device-specific calibration, unified residency accounting and reference qualification for new architectures. No unsupported family was enabled by aliasing.
- **LoRA, GGUF and merge** need broader PEFT and llama.cpp coverage, including MoE and tied weights, and tensor provenance. **Distributed** needs unequal-memory physical hosts and failure injection. No multi-host or NAX hardware was exercised.
- **Supervisor, MCP, Python, GUI and the facade** still need automatic crash reconciliation, retry deduplication, independent MCP client coverage, clean-host wheel qualification, Swift integration and end-to-end guided deployment. The GUI check covered the Rust build only.
- **Speech, vocoder, image, video and music** still need independent, licensed domain fixtures and quality and memory gates. The text benchmarks do not qualify those crates.
- **Competition** still requires controlled head-to-head training and serving against applicable Unsloth, Colibri, MLX-LM, llama.cpp and other baselines from the review. The M4 Max Qwen rerun leaves 4K and 16K first-token leadership unresolved.

## Addendum — 28 December 2026 (`v0.11.0`)

Historical measurements and `0.10.0` packaging records above remain unchanged. Changes landed since `4cd86040` (`main..HEAD`, 92 commits) resolved the following implementation gaps:

- **Architectures (31 → 36, 20 MoE-offloadable)**: Added `DeepSeekV4` (`deepseek_v4`, `deepseek_v41`, `memt_deepseek_v4`), `KimiLinear` / K3 (`kimi_linear`, `kimi_k3`, `kimi_k31`), `Mistral4` (`mistral4`, `mistral_large4`), `Mistral3` / `Pixtral`, `MiniMax-M3-VL`, `Qwen3-Omni` (`pmetal-speech`), `Gemma 3` SigLIP vision, and `Llama 4` vision. Frontier/omni additions are aligned to reference clients and verified on synthetic miniature fixtures pending full local checkpoints; `step5_preview` remains explicitly refused.
- **Serving & batching**: Implemented native Affine and TurboQuant `FusedBatchKVCache`, zero-mutation batched multi-LoRA (`ActiveLoraBatch` / `lora_bgmv_kernel`), automatic tensor-parallel plan wiring, and `IncrementalToolCallStream` across OpenAI, Anthropic, and Responses SSE.
- **Metal 4.1, NAX & ANE**: Added MSL 4.1 NAX quantized matmul (`quant_matmul_nax_metal4`), dynamic `Metal4CommandContext`, live-verified `MTL4CounterHeap`, MLX 0.33 NAX JIT preamble unlock on SDK >= 26.2 (`patch_nax.cmake`), pure-FP16 ANE `SplitArgmaxHead`, and f16 output-sliced ANE+GPU co-execution.
- **Workspace structure & FFI**: Extracted the 5 compiled native LLM engines into `pmetal-native-models` (25 workspace crates + standalone `pmetal-ffi` and `pmetal-gui`), severed `pmetal-models -> pmetal-hub` (moving `fit` and `torch` into `pmetal-core`), gated `pmetal-data/datasets`, removed `tokenizers-legacy` from all crates except `pmetal-data`, and wired `pmetal-ffi --features native` to real MLX inference/streaming/cancellation.
- **Receipts & fuzzing**: Added detached HMAC-SHA256 / Ed25519 signing/verification to `perf_receipt.py` and `quality_receipt.py`, and expanded `fuzz/` to 10 harnesses with nightly CI campaigns.

**Still open**: full-scale real-checkpoint parity for newly added frontier/omni models, physical M5/Apple10 NAX and UltraFusion hardware validation, clean-host SwiftPM integration tests, independent third-party receipt reproduction, and removing `tokenizers-legacy` from `pmetal-data` once upstream `tokenizers 1.x` exposes original-text byte offsets.
