# PMetal 0.9.2 Apple Silicon audit

25 December 2026 · revision `4cd86040` · engineering review and local measurements

For changes since this baseline, see the [implementation report](implementation.md).

## Decision

Keep the tensor runtime, generated job specs, unified adaptation graph and training loop. Spend the next release making **a model that fits, trains, resumes and serves on the customer's actual Mac** a testable promise. The strongest opportunity is one reproducible path from a private dataset to a verified local deployment. The most consequential gaps are where features meet. A request can lose batching when isolation is enabled. The planner can recommend a configuration different from the one executed. Benchmark receipts can pass without a single token.

I would fund three workstreams in order of dependency.

1. **Proof and reliability.** Fix result collection, model identification, plan validation and resume compatibility. Put the actual engine, precision, context, fallback reason and measured memory into one run record.
2. **Performance on real workloads.** Profile long prefill, then make isolated, hybrid and adapter serving fast. Optimize out-of-core workloads for useful tokens per byte read. Require a matched quality floor before selecting a faster path.
3. **Distribution and models.** Ship reference recipes and Swift integration. Add one frontier MoE architecture at a time, beginning with DeepSeek V4 Flash if a target Mac can meet the storage and latency budget. Keep the rest explicitly experimental until verified.

This is a risk-based review across 25 crate directories, including the separate GUI workspace. I inspected manifests, selected implementations, tests, docs and workflows. Depth is greatest for text inference, training, serving and measurement. Media, distributed execution and packaging recommendations are primarily design review. No fleet, multi-Mac, ANE, production load or formal security assessment was performed.

## What ran on the Mac

Apple M4 Max, 40 GPU cores, 128 GB unified memory, Darwin 27.2.0. Built the checkout with the optimized sweep profile and CLI features, shared MLX under the repository's Cargo config. The installed system CLI reported 0.7.1 and was excluded. MLX-LM 0.32.2 used Python MLX 0.32.5. PMetal pins MLX 0.33.0. These library versions and the build profile are potential confounders.

One local `mlx-community/Qwen3.5-0.8B-4bit` snapshot, revision `da28692b5f139cb0ec58a356b437486b7dac7462`. Batch one, 128 output tokens requested. Each length ran PMetal, MLX-LM, MLX-LM, PMetal in fresh processes. Each process warmed up and timed three trials. Medians below cover six trials per engine per length. [Raw measurements](m4-max-4cd86040.csv).

| Input | Engine | Prefill tok/s | Decode tok/s | Reported peak GB |
|---:|---|---:|---:|---:|
| 512 | PMetal | 8,869 | 483.8 | 1.230 |
| 512 | MLX-LM | 9,207 | 481.1 | 1.173 |
| 4,096 | PMetal | 8,797 | 459.5 | 2.069 |
| 4,096 | MLX-LM | 10,150 | 457.1 | 1.776 |

**Profile prefill first.** The 4K PMetal median is 13.3% lower with a 16.5% higher reported peak. Decode is within 1% at both lengths. Treat that as a tie. The tools use different synthetic prompts and accounting conventions. PMetal counts 127 decode transitions in [trial_metrics](../../crates/pmetal/src/native_inference.rs#L667), while the installed MLX-LM stream reports a generated count divided by elapsed time. Peaks are allocator figures, not whole-system residency. These are diagnostics on a small model, insufficient to rank engines or attribute causality.

Reproduce with `M` set to that local snapshot. Run the two infer commands in the order above for each `N` in 512 and 4096.

```sh
cargo build --locked --offline --profile sweep -p pmetal --no-default-features --features cli
target/sweep/pmetal infer --model "$M" --benchmark --benchmark-prompt-tokens "$N" --max-tokens 128 --benchmark-iters 3
mlx_lm.benchmark --model "$M" -p "$N" -g 128 -n 3
```

**Separate correctness check.** All 227 non-stop generated IDs matched across four independent greedy requests. Input lengths matched. The timing trials above had no ID check. PMetal used `infer --chat --no-thinking --temperature 0 --presence-penalty 0 --frequency-penalty 0 --repetition-penalty 1 --max-tokens 64 --json`. Compared `generated_token_ids` with MLX-LM `stream_generate` on a single user message rendered with `add_generation_prompt=True, enable_thinking=False`, excluding the terminal stop event.

| Exact input | Prompt IDs (count) | Matching output IDs |
|---|---:|---:|
| The capital of France is | 17 | 35 |
| Write a Python function to reverse a linked list. | 22 | 64 |
| 请用中文解释牛顿第一定律。 | 19 | 64 |
| Output the integers from 1 to 100 in order. | 26 | 64 |

## Findings in implementation order

### 1. Replace the performance receipt collector before publishing wins

**Reproduced.** Both receipt self-tests passed. This command also returned success and `passed: true` with two empty outputs.

```sh
python3 scripts/perf_receipt.py --name empty --cmd-a 'sleep 0.02' --cmd-b true --pairs 1 --out /tmp/empty.json
```

[The collector](../../scripts/perf_receipt.py#L130) hashes arbitrary stdout. Empty stdout has a nonempty digest. JSON including timings can instead fail with identical IDs. [The loop](../../scripts/perf_receipt.py#L292) warns on multiple digests and picks one set member per side. It does no separate warm-up itself despite [the documented method](../benchmarks.md). Manual samples are assigned a synthetic schedule. [Quality receipts](../../scripts/quality_receipt.py) can record caller-supplied scores. Digest verification establishes consistency of the file, not who ran the experiment or whether a threshold passed.

Replace command mode with versioned per-trial records. Require exact input IDs, output IDs, stop reason, engine build, model and tokenizer revisions, settings, measured phases and error status. Discard warm-up explicitly. Reject missing, empty for a nonempty workload, inconsistent, truncated or non-finite data. Keep imported scores in a separate category. Derive results from retained traces, check both integrity and pass status, and sign release artifacts. An intentional EOS-only fixture needs its own expected result. Exact comparisons require every trial to agree. Lossy quantization and stochastic decoding need preset distribution and task-quality gates. Retain a read-only v1 verifier.

### 2. Rewrite the boundary between planning and execution

**Static finding.** [Core recognizes Qwen 3.6 aliases](../../crates/pmetal-core/src/model_type.rs#L1217). [The trainer reads a raw model type](../../crates/pmetal-trainer/src/planner.rs#L146) and its GDN list omits `qwen3_6` and `qwen3_6_moe`. Thus equivalent Qwen3Next layouts can get different packing and context decisions. [Auto planning](../../crates/pmetal-trainer/src/planner.rs#L395) caps recognized hybrids at 512 and disables packing. [The orchestrator](../../crates/pmetal-trainer/src/orchestrator/run/mod.rs#L156) then merges explicit flags. A pinned 4096 can survive a plan costed at 512. If layer streaming cannot open, the same code can fall back to NF4 double quantization after the planner judged even 4-bit training too large. [The later guard](../../crates/pmetal-trainer/src/orchestrator/paths.rs#L202) warns for Qwen3Next. This is a risk of poor fit, not an observed OOM.

Make the existing resolver authoritative. Use structural traits for recurrence, local attention, MoE dimensions and trainable projections. Resolve user constraints first. Price the **final** configuration including packing, adapter rank, optimizer state, workspace, sequence length and checkpoint support. Return a feasible plan, an explicit uncertainty, or a refusal with alternatives. Reprice every fallback. Run a bounded calibration step before committing a long job. Show the effective plan on all surfaces and compare predicted versus observed peak.

Regression cases should include every alias, nested configs, unavailable SSD streaming, explicit overrides, unknown shapes and a small-memory profile. Require equivalent layouts to agree. Remove the blanket cap only after segmented GDN forward and backward pass independent-document gradient checks at 2K, 8K and 32K. Measure live buffers as well as bytes.

### 3. Make isolated and hybrid serving competitive

[The streaming route](../../crates/pmetal-serve/src/routes.rs#L60) bypasses the pump for a nonzero cache salt, media, prompt logprobs, requested or active adapters. An enqueue error falls back to the single-request path. [That path can run to completion between scheduler ticks](../../crates/pmetal-serve/src/engine/config.rs#L525). [Hybrid models](../../crates/pmetal-models/src/dispatcher/mod.rs#L3479) take a recurrent branch before fused decode is considered. Continuous admission and one batched GPU forward are distinct capabilities. Hybrid prefix reuse already exists in [the pump](../../crates/pmetal-serve/src/continuous_pump.rs#L184), despite a stale setup comment.

First instrument eligibility, actual batch width, queue delay and fallback reason. Carry an opaque cache namespace through admission, lookup, insert and eviction. Preserve isolation while sharing GPU scheduling. Group compatible requests by immutable adapter version and execution layout. Next add a recurrent state pool with indexed gather/scatter, correct slot retirement and rollback. Keep per-slot decode as the oracle. Give media its own prefill budget. Replace unconditional overflow fallback with a bounded policy and a retryable overload response. Do not relax isolation to hit throughput goals.

[Event capacity](../../crates/pmetal-serve/src/continuous_pump.rs#L247) scales with maximum generation length. A stalled receiver can accumulate a whole reply including logprobs. Budget buffered bytes, implement backpressure or explicit slow-reader termination and test disconnects. Shrinking the channel alone would risk losing events because emission uses `try_send`.

**Acceptance** — interleave two keys, two adapters, identical prefixes, divergent suffixes, cancellation and one slow consumer. Check output against serial runs, zero cross-namespace hits, bounded outstanding bytes, slot recovery and p99 wait under sustained overload. Report the fraction of requests taking each engine. [Ledger C2 and C4](../../crates/pmetal-serve/tests/conformance_ledger.rs#L56) currently exercise valid characters through a stop filter and supplied prefix lengths through a scheduler. Link the separate HTTP and cache tests to [the ledger](../conformance-ledger.md) and add an end-to-end byte-split and actual namespace test. These two checks alone cannot prove the stated invariants.

### 4. Protect training data and resumed runs

**Static example.** On a packing-eligible model, set the loader maximum to 4096. Supply 98 samples of 64 tokens, one of 128 and one of 4096. [The p99 function](../../crates/pmetal-data/src/packing.rs#L1188) selects 128. [The batch source](../../crates/pmetal-trainer/src/training_loop/source.rs#L78) also uses that as the individual sequence cap. [The packing plan](../../crates/pmetal-data/src/packing.rs#L805) clips the long sample by 3968 tokens. Short samples still pack together, so [the fallback for single-sequence rows](../../crates/pmetal-trainer/src/training_loop/run.rs#L233) does not resolve it. The log there shows efficiency without truncated counts. If only the tail is supervised, an entire answer can disappear. The runtime does correctly disable packing for unsupported recurrent models, mitigating the planner discrepancy above.

Separate a performance bucket from the user's truncation policy. Put outliers in longer rows or a padded overflow queue. Surface original, retained, supervised and dropped tokens per split and flag zero-label rows. Verify packed versus padded loss and gradients at fixed supervised tokens, including long assistant-only labels and distributed shards. Require explicit policy to discard valid tokens for speed.

**Resume.** Keep transactional markers, optimizer snapshots and [existing continuation tests](../../crates/pmetal-trainer/src/training_loop/tests.rs#L983). [Resume](../../crates/pmetal-trainer/src/training_loop/run.rs#L288) assumes the same data and config. It applies weights before loading the remaining state. [LoaderState](../../crates/pmetal-data/src/dataloader.rs#L73) carries an epoch seed and offset. [Run metadata](../../crates/pmetal-trainer/src/run_manifest.rs#L245) includes a config hash and optional train hash with a 128 MiB auto-hash limit. This is insufficient to establish exact run identity.

Bind the checkpoint commit to a versioned manifest containing weight shard identities, tokenizer and template, ordered dataset shards, loss masks, packing policy, rank topology, optimizer, scheduler and stochastic state or deterministic step keys. Stream hashes during ingestion. Validate everything before mutating weights. Separate strict resume from an explicit weights-only fork. Reorder a same-length dataset, replace a tokenizer, change world size, kill a writer mid-commit and resume with dropout and NEFTune. Require a clear refusal or verified continuation.

### 5. Tune the workload that exceeds memory

[Automatic expert prefetch](../../crates/pmetal-models/src/expert_prefetch.rs#L53) starts with 200 GB/s memory and 2.5 GB/s SSD thresholds. A Markov predictor and bounded worker already exist. [Consumption](../../crates/pmetal-models/src/expert_offload.rs#L1228) calls [a waiting lookup](../../crates/pmetal-models/src/expert_prefetch.rs#L582) by layer before enumerating the window's unique actual experts. A late or inaccurate prediction can delay demand reads. This is a scheduling hypothesis to measure.

Record predicted, useful and late bytes, time blocked, page faults, pressure, per-layer reuse and accepted tokens per verification pass. Compare prefetch off, current, deadline-bounded and oracle trace replay. Prioritize required reads. Cancel low-value work when it competes with demand. Tune cache quotas against actual volume throughput and memory pressure, jointly with speculative depth. Test internal and external drives, cold and warm, prompt and sustained decode. Preserve exact routing as the default. Reject speculative optimizations that improve average throughput by hurting interactive p95 beyond a declared budget.

### 6. Align package and release promises

The [facade defaults](../../crates/pmetal/Cargo.toml#L24) pull in CLI, dashboard, training, distributed and media. Serving and MCP are separate features. Even the [models package](../../crates/pmetal-models/Cargo.toml#L19) depends directly on Hub and data. Separate minimal offline model execution from resolution and orchestration. Offer lean Rust defaults in the next breaking release, explicit product bundles and one fully featured signed installer. Test a clean downstream project for each public crate, including packaging, minimal features, docs, real examples and binary size. Preserve existing flags with a transition guide.

[Release verification](../../.github/workflows/release.yml#L31) relies on prior CI by convention. Signing permits an ad-hoc fallback. Keep the existing provenance attestation, fuzzing, dependency checks and pinned actions. Require successful checks for the exact release SHA, a signed and notarized production lane, component inventory including native MLX and shaders, and offline install/rollback tests. Label local and development builds separately. Ship incident runbooks for memory pressure, stalled streams, disk exhaustion and failed checkpoint restore. Test version skew between GUI, supervisor and installed CLI.

## Competitive position

These are upstream capabilities and targets for comparison. Only MLX-LM was timed locally. Upstream links track moving branches. Pin commits before publishing a comparison. Cross-platform feature lists do not establish Mac training support for every model.

| Reference | What makes it a credible choice | Decisive PMetal test |
|---|---|---|
| [Unsloth and Studio](https://github.com/unslothai/unsloth) | Model recipes, document-to-dataset tools, training UI, export and MLX chat on Apple Silicon | Take a private document set through deduplication, loss-mask preview, fit, SFT, held-out evaluation, PEFT and GGUF reload on a clean Mac. Measure manual interventions and time to a usable artifact. Compare training speed only on mutually supported backends. |
| [Colibrì](https://github.com/JustVugg/colibri) and [experimental Metal backend](https://github.com/JustVugg/colibri/blob/main/docs/metal.md) | Out-of-core expert residency, dedicated family engines including DeepSeek V4/V4.1 Flash and Kimi K3, optional Metal expert compute | Start with shared Qwen4-35B-A3B at a constrained RAM budget. Match weights or measure quality differences. Report bytes per accepted token, cold TTFT, sustained rate, swap and disk traffic. Verify engine-specific Metal support. |
| [MLX-LM](https://github.com/ml-explore/mlx-lm) and [learned quantization](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LEARNED_QUANTS.md) | Native Python baseline, quantized tuning, distributed execution, DWQ, AWQ and GPTQ | Same checkpoint and supervised IDs, wall time to held-out loss and peak physical footprint. Compare quantizers at equal total bytes and quality. Close the observed prefill gap. |
| [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench) and [server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) | Portable GGUF baseline, explicit prompt/decode benchmarks and continuous batching | Load each published GGUF in both engines. Check tokenizer, logits, structured outputs, prompt and decode rate and fit under the same memory limit. |
| [oMLX](https://github.com/jundot/omlx) | Menu-bar management, model residency, continuous batching and tiered SSD prefix reuse | Replay coding sessions with shared system prompts, tool calls, edits, multiple models and restarts. Measure warm TTFT, p99 inter-token delay, eviction cost and SSD writes. |
| [MLX Swift LM](https://github.com/ml-explore/mlx-swift-lm) | Direct SwiftPM LLM/VLM integration and tuning | Build a small native macOS app without Python or a managed subprocess. Provide a Swift package with async streaming, cancellation and explicit session lifetimes over a narrow stable C interface. Test app size, first run, cancellation and cleanup. |

## Model and architecture strategy

- **Protect current coverage.** Make Qwen3.5 dense, Qwen3.6 MoE, Qwen4, Gemma 4 vision and one conventional attention model required fixtures. Include a low-memory quant, real hybrid state, tool use, long context and a routed adapter. Use synthetic fixtures per PR and permitted real weights in a scheduled hardware lane. Keep older architectures with low maintenance cost as regression oracles.
- **Close deliberate gaps.** [Refusals](../../crates/pmetal-core/src/model_type.rs#L166) include DeepSeek V4/V4.1, Kimi K2/K3 and Mistral Large 4. Retain explicit errors until validated. Prototype V4 Flash attention, cache layout and routing separately. Require reference vectors, chunked prefill, cached decode, expert streaming and a measured fit. Prioritize Kimi K3 next only if projected disk bandwidth supports the target workload. Evaluate Mistral wrappers independently. Separate text, vision, training and serving claims.
- **Use one capability record.** Extend ModelProfile and the existing dispatch registry with structural traits, supported execution modes and a link to evidence for each checkpoint, format, backend and hardware family. Generate the support table, CLI diagnostics and GUI options from those records. Differentiate parsed, loaded, reference-checked, trained, served and performance-qualified. A successful config parse cannot promote a model.
- **Retire duplicate policy.** [The dispatcher](../../crates/pmetal-models/src/dispatcher/mod.rs) spans 4431 lines including tests, with config resolution, loading, losses and execution. Separate by responsibility behind existing public entry points. Move native engine selection from the facade into a shared execution API. Keep a straightforward reference implementation and specialized kernels when they earn their cost. Avoid a wholesale MLX replacement. Remove a duplicate only after cross-path parity, measured performance and fallback coverage.

## Crate-by-crate investment decisions

Each row names a current implementation anchor and a proposed independent release test. These are priorities, not assertions that every test is absent. Ship a small downstream consumer, stable error vocabulary, explicit resource ownership and feature matrix per library. Keep the macro coupled to core's schema version and treat apps as products. Forcing every internal module into an independent public SDK would increase compatibility costs.

| Crate | Keep, overhaul or remove | Independent proof of quality |
|---|---|---|
| pmetal | Keep the facade. Move engine policy out of native_inference and inference_runner. Make product bundles explicit. | Minimal Rust consumer, CLI-only and full installer select equivalent plans. Track build time, download size and cold launch. |
| pmetal-core | Extend capabilities and model_type into the common source of execution traits. Own versioned job, event and artifact schemas. | Every alias and nested wrapper resolves identically across planner, loader and surfaces. Test old job migrations. |
| pmetal-core-derive | Keep JobFields. Generate schema snapshots, flag provenance and field-level diagnostics. | Compile-fail cases for duplicate flags, invalid ranges and incompatible defaults. Round-trip generated argv through real CLI parsing. |
| pmetal-data | Split row length from truncation. Isolate the legacy tokenizer behind one adapter until offsets, GGUF and alignment are equivalent. | Compare templates, IDs, offsets and supervised labels on multilingual chat, tools and media. Bound memory during large ingestion. |
| pmetal-hub | Keep transaction and verification logic. Pass immutable local artifacts to consumers. Share fit inputs with planner. | Interrupted and concurrent download, offline replay and corrupt shard tests. Compare predicted and observed residency. |
| pmetal-runtime | Keep InlineArray and MLX autodiff. Separate family execution policy from low-level ops. Move plugin ABI scaffolding to experimental tooling. | Differential op and gradient tests by dtype, strict error propagation across callbacks, allocation counts, graph recompiles and launch traces. |
| pmetal-metal | Keep hardware probes, timeline and kernel contracts. Key tuning by GPU family, OS, shape, dtype and memory tier. | Validate odd dimensions and tails against reference math. Record bandwidth, occupancy and end-to-end benefit. Report ANE cold compile separately. |
| pmetal-cache | Keep state-aware snapshots. Unify accounting for dense KV, compressed blocks, recurrent state and SSD residency. | Stateful replay across eviction, sliding windows, forks, rollback and disk restart. Measure bytes per retained token and hit latency. |
| pmetal-models | Split dispatcher by concern. Make state layout, quantization, offload and batched support discoverable. | Reference prefill and multi-step decode, cache rewind, real checkpoint load and adapter gradient by family. |
| pmetal-lora | Preserve AdaptedModel. Replace per-request weight mutation on the serving path with versioned adapter handles and grouped execution. | PEFT round trips both ways, per-expert gradient checks, tied heads, concurrent switching and unload memory recovery. |
| pmetal-trainer | Preserve token-weighted accumulation and the common loop. Rewrite final plan validation and checkpoint identity. | Equal labeled tokens and target loss versus MLX-LM. Test packed, padded, resumed, full, QLoRA and RL runs independently. |
| pmetal-distill | Keep sparse and sampled teacher caches. Bind cache identity to teacher revision, tokenizer, positions and temperature. | Compare sparse loss and gradients to dense references, report bias, variance, bytes per token and downstream student quality. |
| pmetal-gguf | Keep imatrix and mixed quantization. Establish pinned interoperability fixtures with llama.cpp. | Round-trip metadata, tokenizer and tensor blocks. Cross-load artifacts, measure actual file bytes, logit drift and task accuracy. |
| pmetal-merge | Keep mapped tensors and expert alignment. Make every merge recipe reproducible with a tensor-level provenance report. | Match small dense references, constrain peak memory by shard size, interrupt and retry, reload merged MoE and tied weights. |
| pmetal-distributed | Separate advertised plans from validated transports. Keep placement and wire validation. | Physical two-Mac unequal-memory tests with rank loss and backpressure. Compare convergence, bytes exchanged and speedup over one host. |
| pmetal-serve | Change scheduling, namespaces and flow control first. Keep protocol translation thin. | Run identical cancellation, accounting, tool and error traces through OpenAI, Anthropic and Ollama clients under mixed load. |
| pmetal-supervisor | Keep process groups, bounded logs and sandbox policy. Add a durable lifecycle record shared by clients. | Force parent exit, child timeout, disk full and restart. Confirm cleanup, redaction and unambiguous terminal status. |
| pmetal-mcp | Preserve typed native tools and generated jobs. Distinguish read, compute and external side effects in policy. | Contract tests with an independent client for schema drift, cancellation, duplicate submission and bounded log retrieval. |
| pmetal-py | Keep in-process tensor APIs and supervised jobs distinct in docs. Offer an idiomatic async iterator and explicit close semantics. | Test clean wheels outside checkout, GIL responsiveness, cancellation, exception mapping, stubs and matching Rust outputs. |
| pmetal-gui | Keep generated forms as advanced controls. Lead with guided data, plan, train, compare and deploy. | New user reaches a validated local endpoint offline after artifact import. Check VoiceOver, keyboard use, recovery and CLI export. |
| pmetal-speech | Qualify streaming TTS, ASR and alignment separately. Tie results to language, device and revision. | Fixed licensed clips. Measure WER/CER, timestamp error, time to first audio, underruns and real-time factor. |
| pmetal-vocoder | Keep a standalone waveform API and explicit mel, hop and sample-rate contracts. | Chunked versus whole waveform continuity, spectral error, sustained real-time factor and long-stream memory. |
| pmetal-image | Keep tiled VAE and pipeline boundaries. Standardize scheduler and latent interchange. | Seeded reference latents by step, seam error, perceptual checks and peak GB by resolution. |
| pmetal-video | Keep Wan and LTX family adapters. Share tested tiling, conditioning and memory budgets with image where semantics agree. | Temporal boundary continuity, frames per second, memory by duration and cancellation between denoising steps. |
| pmetal-music | Preserve conditioning contract and timeline. Keep separate from default text installs. | Licensed fixtures for duration and conditioning adherence, chunk continuity, deterministic seeds and peak memory by duration. |

### Removal decisions

- Retire v1 stdout-based scoring for publication, duplicate family string lists, automatic over-budget fallback and implicit truncation below the user's data limit.
- Move `plugin new/list` and [manifest scaffolding](../../crates/pmetal-runtime/src/plugin_abi.rs) behind an experimental feature. I found discovery and scaffolding in [the CLI](../../crates/pmetal/src/main.rs#L874), with no corresponding dispatch consumer in the reviewed sources. Require one working third-party extension and compatibility tests before stabilizing the ABI.
- Remove media, distributed and dashboard dependencies from a minimal SDK default. Keep the features in the installer. Keep tokenizer compatibility until its documented offset, GGUF and alignment consumers have parity.
- Do not delete older model families on age alone. Archive a backend when it has no supported workload advantage, no unique reference role and an identified migration path. Require measured benefit for each new specialized implementation.

## Proposed release sequence and scorecard

| Window | Accountable area | Exit criteria |
|---|---|---|
| Weeks 1–2 | Core, data, trainer, tooling | Negative receipt tests, alias and override tests, preserved long examples, strict resume validation and machine-readable effective plans. Establish clean hardware baselines. |
| Weeks 3–6 | Runtime, models, Metal | Profile 512/4K/16K prefill at fixed IDs. Sweep chunk sizes and trace GDN, attention, temporary buffers, synchronization and logits. Match MLX revision first. Target within 5% of MLX-LM prefill and 10% of peak memory with no material decode regression. |
| Weeks 3–8 | Serve, cache, LoRA | Isolated requests eligible for batching, bounded overload and slow-reader handling. Then recurrent fusion and adapter grouping behind switches. Gate on correctness and throughput at fixed tail latency. |
| Weeks 7–12 | Models, Hub, distributed | Publish an out-of-core comparison and calibrated hardware limits. Qualify one new family only after parity. Publish separate physical and simulated cluster results. |
| Following release | SDKs, GUI, domain owners | Lean downstream install, Swift prototype, reproducible Studio workflow, independently qualified media bundles. Promote only combinations with evidence. |

These are proposed targets and sequencing, contingent on parallel staffing and hardware access. A 5% parity band is a regression target. For a leadership claim require a reproducible user-visible win, for example 20% more supervised tokens/s at equal held-out loss, 20% higher served throughput at the same p99 latency, or a larger usable model within the same memory and latency budget. Publish losses too.

**Minimum matrix.** Low-memory M1, mainstream 16–24 GB Mac, M4 Max 128 GB, a recent NAX-capable device and a physical two-host pair. Record actual OS, power mode, thermals, MLX revision, disk, swap deltas and memory pressure. Measure cold and warm separately. Use at least three ABBA blocks, paired confidence intervals, and longer runs for thermal behavior. Include batch 1/4/16, mixed lengths, 0/50/90% prefix reuse and 30-minute steady state. Record TTFT, inter-token latency, queue time, prompt and decode throughput, peak physical footprint, allocator high-water mark and energy per useful token where measurable.

**Training matrix.** Dense and hybrid SFT, routed QLoRA, preference and rollout training. Hold data order, label mask, precision, effective tokens, optimizer and evaluation set fixed. Count supervised tokens, time to target quality, truncation, peak footprint, checkpoint duration and restore fidelity. Separate rollout generation, reward and update time. Test export by actually loading the adapter in PEFT and the quantized artifact in llama.cpp. For non-equivalent formats present quality versus bytes curves.

**Evidence policy.** Run deterministic CPU fixtures and small graph checks on PRs. Schedule real weights with recorded revision and permission to use them on owned hardware. Run release comparisons from a clean install. Report skipped and unavailable combinations explicitly. Preserve raw traces with privacy-safe public prompts, licensing metadata and versioned validators. Keep generated support docs synchronized with these results.

## Checks performed

- Optimized CLI build, 24 measured timing trials and four greedy comparisons as detailed above.
- Both receipt self-tests and 14 inference sweep Python tests passed. The empty-output false positive reproduced separately.
- Ten trainer integration tests passed under the CI profile, covering `determinism::` and `training_e2e::`. All seven serving conformance ledger tests passed.
- Three opt-in [real-weight serving tests](../../crates/pmetal-serve/tests/batching_real_weights.rs) passed on the same Qwen checkpoint. Per-slot versus single request, hybrid batch versus single request, and hybrid conversation prefix reuse. These establish correctness on the tested paths, with no throughput claim.
- The full workspace suite and competitor training, production serving and media benchmarks were outside this run. No runtime changes were made.
