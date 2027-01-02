# Changelog

All notable changes to PMetal will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.14.0] - 2027-01-02

### Added

- **DirectMetal 2.0 & 2.1 native GPU engine (`pmetal-metal`, `pmetal-models`)**:
  - Reduced single-token decode dispatch count to **5 dispatches/layer** (`144` dispatches/tok on 28-layer Qwen3-0.6B) via fused `rope_kv_flash_decode_d128` (QK-Norm + parallel RoPE + F32/F16 KV write + FlashDecode) and unretained-reference synchronous command-buffer replay.
  - Added specialized `MathMode::Fast` V2 GEMV/GEMM kernels (`v2_q512`, `v2_k4`, `v2_multi3`, `v2_swiglu_simt`) with zero-shift 4-bit dot products, M1–M4 `simdgroup_half8x8` (`16×64`, `64×64`, fused SwiGLU) tiled GEMMs, and per-`AppleGPUFamily` (`Apple7`–`Apple11`) dispatch tuning (`DirectTuningTable`).
  - Added GPU-indirect zero-CPU-sync MoE execution (`direct_metal_engine::moe`), TurboQuant 2/3/4-bit KV compression inside DirectMetal (`direct_metal_engine::turboquant`), expanded architecture loaders (`llama`, `qwen2` biases, `qwen3`, `qwen3_moe`, `mistral`, `mixtral`, `gemma2`, `gemma3`, `phi3`, `phi4`), and Gate 6 poisoned-arena dual-schedule 0-ULP parity tests.
- **Metal 4.1 NAX kernels & toolchain verification (`pmetal-metal`, `scripts/verify_metal_tt.sh`)**:
  - Added Metal 4.1 MPP NAX `W8A8`, `W4A8`, SmoothQuant `W4I8`, `FP8×FP8`, native `MXFP4×MXFP4`, Split-K (`tgid.z`), fused NAX SwiGLU, and per-row I4/I8 decode GEMV kernels with `metal4_dispatch` routing.
  - Added per-shader `-MMD` depfile tracking and strict cryptex `InstalledDir` pinning in `build.rs`, OS/compiler-versioned `MTLBinaryArchive`, CLT-vs-Xcode `SDKROOT` checks in `pmetal doctor`, compile-time MSL↔Rust `*Params` struct ABI reflection (`msl_layout`), and offline Apple9/Apple10 (M5) `metal-tt` verification (`scripts/verify_metal_tt.sh`).
- **Fast-boot `.pmx` repack cache, TurboQuant `PMKV0001`, & bounded MoE residency (`pmetal-cache`, `pmetal-models`)**:
  - Added opt-in 16/64 KiB page-aligned zero-copy `.pmx` repack cache (`repack_cache`) supporting QKV/Gate+Up fusion, AWQ scale folding, `SSM_A_MATRIX` f32+CPU safety guards, UBC prefill-to-decode warmup, and `--mlx-passthrough`.
  - Added TurboQuant 2/2.5/3/4-bit KV persistence in `PMKV0001` with CRC32C + AEAD integrity, Ghost-LFU-SLRU bounded MoE expert residency with Mach `phys_footprint` caps, `0 B` swap guards, request-scoped `mlock`, and passive zero-spin wait policies.
- **Enterprise serving contracts, shared-prefix blit-clone, speculation & ANE co-execution (`pmetal-serve`, `pmetal-models`, `pmetal-metal`)**:
  - Added formal `ExactnessCertificate` (`Approximate < DistributionExact < SeedPathInvariant`) and sticky `ProvenanceTaint` flags surfaced via HTTP headers (`X-PMetal-Exactness`, `X-PMetal-Taint`, `X-PMetal-Engine`, `X-PMetal-Min-Exactness`), JSON `pmetal_contract` metadata, and Prometheus `/metrics`.
  - Added mid-tick partial token emission, schedule-exact `decode_replay` preemption resume, speculative `overshoot` clamping, GPU blit-clone shared-prefix cold-burst coalescing (including hybrid KV+GDN states), noise-free greedy draft trees, folded INT8 Markov fusion, SystemOne 4-route aliases (`/v1/systemone`, `/v1/decisions`, `/systemone`, `/decisions`, plus `/api/hello`), and DirectMetal serving backend selection.
  - Replaced busy-spin loops in `ane::coexec::sync` with passive exponential backoff and added `AneParallelDraftScheduler` plus `PowerAwarePrefillController` tri-processor thermal-aware GPU+ANE+AMX prefill splitting.
- **Token-balanced CPU scheduling & ARM64 NEON/SDOT acceleration (`pmetal-data`, `pmetal-gguf`, `pmetal-metal`)**:
  - Added heavy-tail-proof `CpuGrid` parallel partitioning, SWAR SIMD JSONL/streaming tag scanning across all supported reasoning/tool families, ARM64 NEON/SDOT GGUF quantizers and dot products, and vectorized BF16↔F32/F16 conversion (`neon_convert`).
- **Out-of-core media LoRA, certified Mac recipes, ReMoE & agent CLI (`pmetal-core`, `pmetal-trainer`, `pmetal`)**:
  - Added `PSSS` out-of-core media LoRA training (`FLUX.1`, `Wan2.2`, `LTX-Video`, `ACE-Music`), closed-loop `ReMoE` router-locality fine-tuning, `auto_drafter`, 15 certified Apple Silicon recipes (`M1 8G`–`M5 Max 128G`), versioned agent JSON envelopes (`pmetal.error.v1`, `pmetal.needs_input.v1`, `pmetal.fit.v1`, `pmetal.launch.v1`), `pmetal launch` for 6 local coding agents, and upgraded tamper-evident ABBA benchmark receipts (`scripts/perf_receipt.py`, `scripts/bench_abba.py`).
- **GUI & TUI Wave 1–2 overhaul (`pmetal-gui`, `pmetal`)**:
  - Added Warm Paper & Deep Obsidian GUI design system, overlay titlebar, platform IPC commands, dataset tools, `visible_when` engine, and TUI hit-tested mouse support, 15 WCAG AA themes, 2-tier header, and command palette.

### Fixed

- **SwiftPM `PMetalKit` session handle separation (`pmetal-ffi`)**: fixed session-handle lifecycle routing in `PMetalKit.swift` and added Rust, C99 `-Werror`, and SwiftPM `PMetalKitTests` verification coverage.
- **TUI layout, mouse interaction, and Monitor traces (`pmetal`)**: routed session split ratios through both standard and monitored training forms with divider hit targets; moved Models/Datasets scrollbars inside their tables with reserved column width and persistent thumb-to-selection sync across tables and form lists; protected unfinished inline field edits against click, drag, and wheel focus steal until applied or cancelled; unified Monitor Loss, Learning Rate, and Throughput plots onto a single shared step history with zoom/pin/hover inspection; and reserved dedicated rows and label padding in the 100-column Monitor stats and timing panels.
- **GUI single-mount inference inspector & toggle hit targets (`pmetal-gui`)**: mounted `ChatParamsPanel` once without duplicate IDs, scoped drawer backdrops cleanly below the sidebar, and expanded toggle checkbox hit targets across WebKit viewports.

## [0.13.0] - 2027-01-01

### Added

- **Direct-Metal & Metal 4 hardening (`pmetal-metal`, `pmetal-models`, `pmetal`)**:
  - `metal4_sentinel`: GPU `fillBuffer` start/finish marks and stage barriers classifying submissions as `Completed`, `SkippedNotStarted` (retryable `SubmissionSkipped`), or `PartialFault` (sticky `gpu_error`), with fault-injection hooks.
  - `PMETAL_METAL_SPIN_US` passive-wait SoC power discipline in `metal4_encoder` (default `200 us`, cap `250 us`, `0` = immediate blocking wait) and split `hazard_tracker` + `metal4_compute_encoder` modules.
  - RAII `PinnedPageRange` (`mlock`/`munlock` with graceful degradation on `RLIMIT_MEMLOCK`) in `memory_lock`.
  - F32 accumulator audit and `tensor_is_aligned` guards across `gguf_quant` and `direct_llm` kernels, plus SIMD8 packed weight unpack helpers in `direct_llm_ops.metal`.
  - Ordered-key GPU sampling (`direct_llm_sample.metal`, `kernels/direct_llm/sample.rs`, `DirectSampleConfig`, `decode_token_sampled`, `sample_logits_slice`) handling top-`k <= 64`, NaN/Inf, and `±0` tie-breaking.
  - SafeTensors loading in `--backend direct-metal` (`DirectWeight::{AffineQuant, Mxfp4, Fp8E4m3}`, `direct_metal_engine/safetensors.rs`) supporting dense Llama/Qwen2/Qwen3/Mistral F32/F16/BF16/MLX-AffineQuant/MXFP4/FP8 including quantized `embed_tokens` and tied `lm_head`.
- **MoE compression, routing, PLE cache, speculation & GGUF format stamps (`pmetal-models`, `pmetal-runtime`, `pmetal-gguf`, `pmetal`)**:
  - `PackFormat::Int4RowRans256` (`pack_experts/rans*.rs`, `pmetal.int4-rans256-g0.table` JSON + strict base64 + IEEE CRC-32, scalar and 4/8-way unrolled decoders, strict framing/amplification/final-state validation, `RepackManifest` SHA-256 verification).
  - `ExpectedReusePolicy` (`--expert-cache-policy expected-reuse`, halving every 16 decode steps; `Slru` remains default) plus `mincore_pages_resident` and `madvise(MADV_WILLNEED)` in `expert_prefetch`.
  - Opt-in `--cache-route` (`CacheRouteConfig` default off, tier preference past top-`J`, `route_alpha`, swaps/agree/KL telemetry) and `FastExpertsConfig` preserving full top-`K` mass.
  - Bounded direct-mapped `PleRowCache` (`pmetal-runtime/src/ple_cache.rs`, `--ple-cache-mb`, `PMETAL_PLE_CACHE_MB`, misses loaded outside mutex) wired into `DiskEmbeddingTable`.
  - `AdaptiveSpecGate` (cost/value `E(k)/cost(k)` with `rho`, periodic probing/refresh, 10-bin confidence scheduling) and `AdaptiveDraftVocab` (halving/1024, 3/4 tail, atomic CRC-32 persistence).
  - `dflash2_tree` multi-source feature routing (`DFlashTargetFeatureSource`), `ConfidenceHead`, `TreeRoundsPlanner`, and `check_dflash2_target_compatibility` supporting quantized KV and multimodal targets.
  - `pmetal-gguf` `FormatStampRegistry` (`pmetal.fmt`, `pmetal.container.formats`, `GgmlType::{Pq2_0, Ptq1_0, Iq2Ah}`, 4096-entry cap, multi-shard conflict refusal, mandatory `int4-rans256-g0` stamp-gated dispatch, and `fp8-e4m3-b128` scale check).
- **Out-of-core Apple Silicon training guards & prover (`pmetal-trainer`, `pmetal`)**:
  - `MemoryWatchdog` (`sysctl` swap/VM pressure + `statvfs` disk headroom via injectable `SystemMemoryProbe`) wired into `StreamedLoraTrainer` and opt-out flag `--no-memory-guard`.
  - `pmetal doctor --self-check` (`~/.pmetal/self_check.json` caching `bf16_fp32_matmul_accuracy`, `quantized_dequant_exactness`, and `tiny_streamed_determinism`).
  - `pmetal verify --prove-streamed` emitting `pmetal.prove.v1` JSON receipts comparing resident vs streamed LoRA losses, gradient norms, and per-tensor SHA-256 digests.
  - 4 KiB-aligned `PSSS` v1 slab store (`model.sss` + `model.sss.idx`, `crc32c`, crash-safe `.tmp` + `fsync` + rename) and `volume_selector` (`>= 10%` free headroom).
  - Running-LSE vocab-chunked loss (`chunked_loss.rs`, softcap & `-100` ignore) with deterministic keyed BF16 stochastic rounding and split-BF16 `Bf16StochasticAdamWStep`, plus structured `pmetal.error.v1` preflight validation and exit codes `0..=6`.
- **Enterprise serving & prefix caching (`pmetal-cache`, `pmetal-serve`)**:
  - `plan_system_tools_save_point` (4096-token grid with `>= 2048` margin) and `canonical_json_bytes` wired into `KvConfigFingerprint`, `pmkv`, `prefix_cache`, and `prefix_disk`.
  - Mid-chat dynamic tool definitions (`dynamic_tools.rs`, preserving earlier prompt tokens bit-identically), `supports_dynamic_tools` on `GET /v1/models`, and `DeclaredToolGuard` demoting undeclared tool calls to text with telemetry.
  - `HealthThroughputSnapshot` on `GET /health` alongside `"status": "ok"`, and `resolve_sampling_defaults` inheriting `generation_config.json` defaults while `temperature: 0` forces greedy decode.
- **Release automation (`.github/workflows/release.yml`, `scripts/update_homebrew_tap.py`)**:
  - Added automated `update-homebrew` workflow job opening formula and cask bump PRs on `Epistates/homebrew-tap` from release `SHA256SUMS` when `HOMEBREW_TAP_TOKEN` is configured.

### Changed

- **Unified metadata & CLI surfaces**: standardized custom format metadata keys to `pmetal.fmt`, `pmetal.container.formats`, and `pmetal.int4-rans256-g0.table`; regenerated `crates/pmetal-gui/src/lib/specs.generated.ts`, updated `pmetal.pyi` and CLI docs (`infer`, `serve`, `train`), and allowlisted `verify --prove-streamed` as CLI-only.

### Fixed

- **Tokenizer JSON UTF-8 & escape pre-validation (`pmetal-data`)**: validated full UTF-8, `serde_json::Value`, and JSON-escaped `Precompiled` normalizers in `TokenizerEngine::from_bytes` to prevent panics on malformed tokenizer bytes.

## [0.12.0] - 2026-12-31

### Migration

- **Removed deprecated `native-models` feature (`pmetal-runtime`)**: the no-op compatibility alias introduced in `0.11.0` has been removed; depend on `pmetal-native-models` directly or use `pmetal`'s `models` / `native-only` features.
- **C99 ABI bumped `0.2.0` → `0.3.0` (`pmetal-ffi`)**: added `PMETAL_ERR_GPU = 10`, `pmetal_model_config_sizeof`, `pmetal_get_config_into`, `pmetal_gpu_error`, and `pmetal_clear_gpu_error`. Rebuild native/Swift/Node consumers against the new header and shared library.
- **Packed GDN enabled by default (`pmetal-runtime`)**: `PMETAL_PACKED_GDN` now defaults to ON for Gated Delta Net models (opt out with `PMETAL_PACKED_GDN=0`).
- **SLRU default MoE expert cache policy (`pmetal-models`, `pmetal`)**: `ExpertCachePolicy::Slru` is now the default eviction policy (`--expert-cache-policy slru|lfu|lru`).

### Added

- **Direct-Metal zero-allocation engine & 23-format GGUF kernels (`pmetal-metal`, `pmetal-models`, `pmetal-data`, `pmetal`)**:
  - First-class `--backend direct-metal` (plus `PMETAL_DIRECT_METAL=1` env alias with graceful fallback) powered by `DirectMetalDecoder`, `MetalWorkspaceArena`, and pre-baked `DispatchTable` decode replay (updating only `pos_offset` and `kv_len` inline constants in place for zero-allocation steady-state greedy decode).
  - Zero-expansion `DirectWeight::{F16, Bf16}` GEMV (`M <= 8`) and 32×32×32 `simdgroup_float8x8` MMA GEMM (`M > 8`), zero-dequant `GgufMetalLinear` across all 23 GGML formats (`static_assert`-verified against `ggml-common.h`), `embed_lookup_f32`/`vec_add_f32`/`linear_f32`, and `DirectTransformerPipelines`.
  - Runtime MSL dual-mode fallback (`MathMode::Safe` + `MathMode::Fast`), dynamic `MTLBinaryArchive`, `reload_metallib`, double-buffered hazard-tracked `metal4_encoder` with 2 MiB staging ring, `PlacementSparseHeap`, and `AnePrefillSplitter`.
- **`PMKV0001` `.pmkv` SSD prefix cache (`pmetal-cache`, `pmetal-serve`, `pmetal`)**:
  - Single-file `.pmkv` SSD cache with `aarch64` `__crc32cd` 3-way CRC32C, header-only boot scan, lazy payload verify/unlink, `KvConfigFingerprint`, `O_NOFOLLOW`/`fsync`+rename, 32 GiB LRU cap, zero-RAM mode, and optional RFC 8439 ChaCha20-Poly1305 4 MiB chunked AEAD.
  - `PagedPrefixStore` `MANIFEST_VERSION = 2` supporting quantized KV and hybrid GDN/Mamba-2 boundary snapshots, plus `disk_hits`/`ssd_hits` telemetry and `pmetal_prefix_cache_disk_hits_total`.
- **SLRU MoE expert offloading, `PMEX0001` codec, AWQ & expanded GGUF (`pmetal-models`, `pmetal-gguf`, `pmetal`)**:
  - 2-segment intrusive SLRU + 16-sample TinyLFU (`65_536`-op decay, prefill-freq seeding, 4× MTP boost, active-layer pin), `SizeClassPool`, `host_statistics64` budget, `routed_with_shared` GPU–SSD overlap, `MultiArenaSlotView`, and `F_RDAHEAD=0` decode FDs.
  - `PMEX0001` aligned expert archive and unified `PackFormat::{Affine, MxFp4, NvFp4, MxFp8, Int8Row, Int4Row}` public codec (`EncodedExpertMatrix`, `encode_expert_matrix`, `decode_expert_matrix`).
  - Streaming mmap `awq` norm-folding with `--isq-imatrix` / `DynamicModelLoadOptions::with_isq_imatrix` routing past streaming ISQ into `apply_isq_with_awq`.
  - 11 expanded GGUF architecture routes, `GgufPackedTensor`, and LFM3 hybrid `layer_types`, `shortconv_l_cache`, and `frequency_factors` RoPE support.
- **Batched speculation, enterprise serving, voice, SDKs & TUI/CLI (`pmetal-serve`, `pmetal-speech`, `pmetal-ffi`, `pmetal-node`, `pmetal-py`, `pmetal`)**:
  - Batched speculative verification (`--speculate`, `SlotForward::forward_verify_batch`, `rollback_slot`, `drive_batched_spec_verify_step`, `resolve_auto_speculator`).
  - Enterprise compatibility routes (`/v1/tokenize`, `/v1/detokenize`, `/v1/apply-template`, `/v1/files`, `/v1/batches`, `/props`, `/slots`, `POST /v1/models/{load,unload}`, resumable `/v1/stream` and `/v1/streams/lookup`) plus extended `/v1/metrics` and `/admin/api/overview`.
  - 32 ms / 512-sample / 16 kHz VAD, embedded English G2P, cancellable `KokoroTts::synthesize_stream`, and `ComposableVoiceBackend` with barge-in.
  - Standalone `@pmetal/node` SDK (`crates/pmetal-node/`, `bun:ffi` + `koffi`, zero `node-gyp`) with workspace version checks and CI `bun test`; iOS/MacCatalyst `Package.swift` and `PMetalKit.swift`.
  - `pmetal-py` `Model.{generate_json,chat_with_tools,decide}` and `pmetal.speak` (`gil_used = false`), `pmetal launch` CLI (emitting `export ANTHROPIC_API_KEY=""` for Claude Code), `--plain` abortable stderr HUD, and 24-bit TrueColor Braille `ServeTab` / `cli::serve_hud`.
- **Native Rust/MLX MiniCPM-o 5.5 Token2Wav vocoder (`pmetal-vocoder::token2wav`)**: pure-Rust/MLX StepAudio2/CosyVoice2 pipeline loading `flow.pt`, `hift_original.pt`, `hift.pt`, `campplus.onnx`, and `speech_tokenizer_v2_25hz.onnx` with zero Python, libtorch, or ONNXRuntime runtime dependencies (`CausalMaskedDiffWithXvec`, 16L Causal `DiT`, `UpsampleConformerEncoderV2`, `StepAudio2HiFTGenerator`, `CausalHiFTGenerator`, `S3TokenizerV2`, `StepAudio2CampPlus`), SHA-256 disk-cached `VoicePromptCache` (`prepare_prompt_file_cached`), and streaming `Token2WavStreamSession` with `3×4218` silence prefix priming (`T2W_SILENCE_TOKEN`), mel-prefix flattening, and 30 ms raised-cosine seam notching (`apply_seam_notch`).
- **Complete MiniCPM-o 5.5 Simplex & Full-Duplex Omni stack (`pmetal-speech`, `pmetal-models`, `pmetal`, `pmetal-serve`)**:
  - Streaming Whisper audio input parity (`StreamingMelProcessor`, `MiniCpmOAudioStreamCache`, `-10 dB` mel floor under 5 s, 30 s offline chunking), `MiniCpmOTtsSession` / owned `MiniCpmOTtsSessionState`, seeded `SplitMix64` sampling, and `qwen3_native::try_generate_with_hidden`.
  - CLI multimodal/audio flags (`--audio`, `--video`, `--ref-audio`, `--output-audio`, `--tts-steps`) and `pmetal-serve` `input_audio` / `audio_url` input, video frame extraction, and non-streaming audio replies (`modalities: ["text", "audio"]`).
  - Streaming 3-D Canvas M-RoPE (`CanvasImageSpec`, `CanvasStreamPositions`), 1-second TDM full-duplex engine (`MiniCpmODuplexSession`, `DuplexTokenTable`, binary `<|listen|>`/`<|speak|>` softmax gate with `0.3` default threshold, turn lock, and barge-in interruption), and dual-slot `FcDuplexSession` (all 47 `FcSpecialTokenKey` entries, pure-Rust MiniCPM4 XML and OpenAI JSON tool serialization with CDATA and schema-guided `cast_by_schema` supporting local `$ref`/`anyOf`/`oneOf`, `FcProtocolFsm`, and `FcConstrainedDecoder`).
  - OpenAI Realtime-compatible WebSocket endpoint (`GET /v1/realtime`, `pmetal_serve::realtime`) built on pure-Rust RFC 6455 `crate::websocket` (zero `unsafe`, zero new WS dependencies) with Host/Origin CSWSH guards, `ws_permits` connection caps, PCM16 base64 codec and linear resampler, `session.update`, `input_audio_buffer.{append,commit,clear}`, `conversation.item.create` (including `input_image` and `function_call_output`), `response.{create,cancel}` barge-in, and a text-only fallback for non-MiniCPM-o models.
- **Sliding-window KV surgery (`pmetal-cache`, `pmetal-native-models`)**: added `DenseLayer::evict_middle`, `KVCache::trim_sliding_window` / `KVCache::evict_range`, and `NativeCache::trim_sliding_window`, preserving leading system attention sinks and monotonic RoPE offsets while leaving hybrid GDN `MambaCache` intact.
- **LES 2.0 MoE expert prefetching and hot-expert pinning (`pmetal-models`)**: expanded `AsyncExpertPrefetcher` to 8 slots (`MAX_PREFETCH_SLOTS = 8`), added cross-layer router-projection `RouterLookaheadTable` with adaptive lookahead depth (4–8) and Markov fallback, `evict_passed_layers`, and 25%-capped `HotExpertPinner` in `ExpertCache`.

### Changed

- **Bundled MLX upgraded to `0.34.0` (`pmetal-runtime`)**: updated `BUNDLED_MLX_GIT_TAG` and `cmake/CMakeLists.txt` to upstream `main` commit `dc57a4699930bb992b7add01b652207a27971dea` (awaiting upstream `v0.34.0` tag) with `QuantizedMode::Fp8 = 4`, JIT-only NAX preamble unlock keeping `air64_v26-apple-macosx14.0.0` `cholesky_update_l`/`u` and inlined SVD lambdas, resolved C++20 `CustomKernelFunction::operator()` call sites, and `PMETAL_MLX_SRC_DIR`.
- **Packed GDN, tree-verify & grammar pruning (`pmetal-runtime`, `pmetal-native-models`)**: hoisted decay and balanced reduction tree in `gdn_packed.rs`, replaced host `Vec<i32>` + `take_axis` with `slice` + `contiguous` in `conv_with_history`, lifted BF16-only tree-verify restriction (uniform/mixed-bit/QJL affine KV + exact `TurboQuantCheckpoint`/`NativeTurboQuantCheckpoint` rollback), and added grammar-bitmask subtree pruning with fused `ConvAncestors`.
- **Module hygiene & stale shim removal**: split all 10 oversized newly added files into cohesive `<= 800` LOC submodules (`check-file-size.sh --strict`: 0 flagged) and removed dead code and legacy MLX `0.33` build/cache shims.
- **MiniCPM-o 5.5 4-bit MLX quantization & Apple Silicon optimizations (`pmetal-runtime`, `pmetal-native-models`, `pmetal`, `pmetal-speech`, `pmetal-vocoder`)**:
  - Preserved multimodal auxiliary towers (`vpm.*`, `vit_merger.*`, `resampler.*`, `apm.*`, `audio_projection_layer.*`, `tts.*`, `visual.*`, `vision_tower.*`, `audio_tower.*`) in original precision during quantization, added fused 3D expert quantization and `qwen3_native::load` split/override support (`MlxQuantization::has_override`), mirrored `assets/` and multimodal metadata files in `pmetal quantize`, and unblocked `--experts-dir` for MiniCPM-o multimodal inference.
  - Pre-transposed 20L TTS dense MLP weights to run `compiled_dense_mlp_weight_fixed` on decode with `GenerationStream`, `WiredLimit`, and GPU greedy `ops::argmax`.
  - Defaulted Token2Wav flow encoder and 16L DiT to `Token2WavPrecision::BFloat16` (keeping ODE accumulation and HiFT in FP32) with fused `layer_norm`, fused `sdpa_with_mask`, batched 5-step ODE evals, and `DEFAULT_CAUSAL_FLOW_STEPS = 5` / `DEFAULT_SIMPLEX_FLOW_STEPS = 10`.

### Fixed

- **Metal 4 stage barrier masks (`pmetal-metal`)**: fixed SDK constants (`MTLStageResourceState = 1<<26`, `MTLStageDispatch = 1<<27`, `MTLStageBlit = 1<<28`).
- **`direct-metal` validation, TTFT & `pmetal-ffi` GPU error latching**: fixed `direct-metal` TTFT accounting and explicit incompatible-flag errors (`--backend direct-metal` rejects non-greedy temperature, `--fp8`, etc.), and routed `pmetal-ffi` `ModelLoad`/`Internal` Metal and OOM errors to `PMETAL_ERR_GPU = 10` through `run_ffi`.
- **GUI generated spec types (`pmetal-gui`)**: regenerated `src/lib/specs.generated.ts` to match `InferSpec` and `ServeSpec`.
- **Metal GPU timeout on slow/external sharded loads (`pmetal-runtime`, `pmetal-native-models`)**: materialized raw CPU `Load` ops shard-by-shard in sorted order (`native_loader::load_shards_into_map`, `for_each_shard_filtered_cancellable`, `load_shards_filtered_into_map`) across `qwen3_native`, `gemma4_native`, and `native_checkpoint` to prevent `kIOGPUCommandBufferCallbackErrorTimeout` command-buffer watchdog failures.
- **Post-eviction KV capacity and rollback bounds (`pmetal-cache`)**: updated `DenseLayer::update` and `DenseLayer::max_rollback` to track retained slots (`prefix_len + filled`) instead of monotonic `seen` on non-windowed layers so streaming appends and rollbacks remain valid after sliding-window KV surgery.

## [0.11.0] - 2026-12-29

### Migration

- **Native LLM engines extracted to `pmetal-native-models`**: `deepseek_native`, `gemma4_native`, `gpt_oss_native`, `llama4_native`, `qwen3_native`, `native_checkpoint`, and `pmetal_runtime::native::*` moved from `pmetal-runtime` into the new `pmetal-native-models` crate (enabled transitively by `pmetal`'s `models` and `native-only` features; `pmetal-runtime`'s `native-models` feature is now a deprecated no-op). Update Rust imports from `pmetal_runtime::*_native` to `pmetal_native_models::*_native`.
- **Leaner dependency graph (`pmetal-models`, `pmetal-core`, `pmetal-data`)**: severed `pmetal-models -> pmetal-hub`; moved `fit` and the restricted PyTorch pickle/ZIP reader (`torch`, gated behind `feature = "torch"`) into `pmetal-core` (re-exported by `pmetal-hub`). `pmetal-data` now gates Arrow/Parquet/CSV/`flate2`/`memmap2` behind a default-on `datasets` feature; inference crates disable it (`default-features = false, features = ["runtime"]`).
- **Tokenizer migration**: removed `tokenizers-legacy` from the CLI, server, and `pmetal-speech` (`cohere_asr` and `WhisperAsr` now use `tokenizers 1.0.1`). `tokenizers-legacy` (`0.23.2`) remains isolated solely inside `pmetal-data` for SFT byte offsets.
- **Stricter MCP server defaults**: external MCP client tools (`mcp_external_tools`, `mcp_external_call`) now require `PMETAL_MCP_ALLOW_EXTERNAL_MCP=1`; `start_serve` auto-mints an ephemeral `PMETAL_API_KEY` (passed via env, never argv) when unset and gates non-loopback `host`, `prefill_bind`, `prefill_peer`, `peer`, `lan`, and `web_search` behind `PMETAL_MCP_ALLOW_REMOTE_BIND=1`; `merge_models` refuses YAML `config` files over MCP; `PathPolicy` blocks sensitive credential dotfiles (`.ssh`, `.aws`, `.gnupg`, `.kube`, `.docker`, `.netrc`) and broad system roots via `roots/list`; `PMETAL_MCP_READ_ONLY=1` disables all non-read-only tools.

### Added

- **Frontier LLM, VLM & omni architectures (`pmetal-core`, `pmetal-models`, `pmetal-speech`, `pmetal-data`)**:
  - **DeepSeek-V4 / V4.1 Flash** (`deepseek_v4`, `deepseek_v41`, `deepseek_v41_text`, `memt_deepseek_v4`): mHC residual expansion, Engram n-gram memory, sparse MLA / shared-KV MQA, `sqrtsoftplus` / `hash_moe` routing, and SSD expert offloading.
  - **Kimi-Linear / K3 / K3.1** (`kimi_linear`, `kimi_k3`, `kimi_k31`) and **Kimi K2 / K2.5 / Kimi-VL** (`kimi_k2`, `kimi_k25`, `kimi_vl`): 4D chunkwise KDA prefill, hybrid KDA + MLA + MoE, optional BlockAttnRes, and lazy **MoonViT** vision tower.
  - **Mistral 3 / Ministral 3 / Pixtral** (`mistral3`, `ministral`, `ministral3`, `pixtral`) and **Mistral 4 / Mistral Large 4** (`mistral4`, `mistral_large4`): QK-norm / per-layer SWA, MLA + DSA sparse indexer with cross-layer KV/index sharing, MoE, and lazy Pixtral vision.
  - **Vision & omni towers**: Gemma 3 lazy SigLIP vision (`siglip_vision`), Llama 4 vision (`Llama4ImageProcessor`), MiniMax-M3-VL (`minimax_m3_vl`) vision tower/patch merger/projector, **Qwen3-Omni** (`qwen3_omni_moe`, `qwen2_5_omni`, `qwen2_audio`, `fish_qwen3_omni`) pipeline, MoE talker, and audio M-RoPE, and **MiniCPM-o 5.5** (`minicpmo`): Qwen3.5-MoE (`llm.*`) backbone with `pack-experts` support, `MiniCPMVImageProcessor`, NaViT 16× vision tower (`vpm.*`, `vpm.vit_merger.*`, `resampler.*`) + Canvas 3-D M-RoPE wired into `pmetal infer` / `pmetal serve` (video frames passed as images), Whisper-medium audio encoder (`apm.*`, `audio_projection_layer.*`), and 25 Hz S3 discrete speech token decoder (`tts.*`; waveform vocoding uses the checkpoint's external `assets/token2wav_causal_vocoder`). *(Note: frontier/omni additions follow published reference-client specifications and are verified on synthetic miniature fixtures pending full local checkpoints.)*
- **Metal 4.1, Apple10 NAX & ANE (`pmetal-metal`, `pmetal-runtime`, `pmetal-models`)**:
  - MSL 4.1 NAX quantized matmul (`quant_matmul_nax_metal4.metal`), dynamic Metal 4 command encoder (`metal4_encoder.rs`), `MTL4CounterHeap` timeline backend, raw-buffer offsets, and `metal4_dispatch` hook.
  - MLX 0.33 NAX JIT preambles unlocked on macOS SDK >= 26.2 via `FetchContent` `PATCH_COMMAND` (`patch_nax.cmake`) while keeping macOS 14.0 deployment compatibility, with `is_nax_available()` and `enable_m5_nax_tuning()`.
  - Pure-FP16 ANE `SplitArgmaxHead` (factored `G x B` in-graph argmax, verified on macOS 27.2.1 ANECompiler) and opt-in f16 output-sliced ANE+GPU co-execution (`ane::coexec`).
- **Runtime kernels, quantized batched serving & caching (`pmetal-runtime`, `pmetal-cache`, `pmetal-serve`, `pmetal-models`)**:
  - Native Affine and TurboQuant support in `FusedBatchKVCache` (`fused_turbo.rs`) with quantized batched attention.
  - Zero-mutation batched multi-LoRA (`lora_bgmv_kernel`, `ActiveLoraBatch`) and automatic tensor-parallel sharding plans in `pmetal-serve` continuous batching.
  - Runtime-parameterized SDPA, batched/tree GDN, 4D chunkwise KDA, GPU Qwen4 n-gram hash kernel, varlen packed SDPA, `IncrementalDecoder` (`pmetal-data`), and `IncrementalToolCallStream` across OpenAI Chat, Anthropic Messages, and OpenAI Responses SSE streams.
  - Streaming in-situ quantization (`--isq`), quantized Clef decision backbones (on-demand LM-head row dequantization), and unified `LoadPolicy` / `MemoryBudget`.
- **GGUF ultra-low-bit IQ1–IQ3 quantization (`pmetal-gguf`, `pmetal`, `pmetal-core`)**: implemented `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, and `IQ3_S` encoders (`iq_encode.rs`), AArch64 NEON SIMD dequantization (`neon.rs`), and CLI/spec recipes with sensitive-tensor promotion (33 GGUF methods total).
- **Multi-Mac cluster inference (`pmetal-distributed`, `pmetal`, `pmetal-serve`)**: added `pmetal cluster infer` (layer-sharded pipeline-parallel and hybrid JACCL tensor-parallel inference via `DynamicModelStageExecutor` and `HybridJacclPpOrchestrator`), expanded `tensor_parallel::plan` (DeepSeekV4, KimiLinear `plan_kda`, Mistral4), GPU-resident collectives (`mlx-collectives`), and parallelized AEAD transport.
- **Training acceleration (`pmetal-lora`, `pmetal-trainer`, `pmetal-distill`)**: packed varlen SDPA (`supports_varlen_packed_sdpa`), Level 1 (`CompiledStepOps`) & Level 2 (`compile_step`) compiled step execution, `continual_guard` (`DeltaJournal` crash-recoverable rollback & regression gates), chunked distillation losses (`losses::chunked`), and MoE QLoRA / expert `alpha_pattern` persistence.
- **Standalone C99 ABI & SwiftPM wrapper (`crates/pmetal-ffi/`, `PMetalKit`)**: versioned C99 ABI `0.2.0` (`pmetal.h`), opaque `PMetalEngine*`/`PMetalSession*` handles, `pmetal_set_metallib_path` + `PMetalEngine.configureMetallib(in:)`, `catch_unwind` panic boundaries, streaming token callback with cancellation flag, `AsyncThrowingStream` Swift API, `just build-xcframework` (`PMetal.xcframework` auto-detection in `Package.swift`), and `--features native` MLX inference wiring.
- **Warm TUI/GUI chat & Python SDK upgrades (`pmetal`, `pmetal-gui`, `pmetal-py`)**: persistent loopback warm `pmetal serve` chat in TUI and desktop GUI (plus `WorkflowWizard`, `MemoryTelemetry`, modular chat UI), full `PMetalError` exception hierarchy, zero-copy `ExternalBuffer` (DLPack & PEP 3118), async streaming, Unsloth parity expansions, private shared relocatable `libpmetal_mlx.dylib` packaging across Python wheels and desktop `.app` bundles (no duplicate static MLX or `mlx-metal` collisions), and PEP 427 Mach-O wheel signing (`scripts/sign_wheel.py`).
- **Fuzzing, signed receipts & media parity**: expanded `fuzz/` to 10 harnesses (added `safetensors_index`, `serve_stream`, `distributed_wire`, `tokenizer_parse`; in-memory ZIP/ZIP64 `torch_pickle`; nightly 30-minute campaign); added optional detached HMAC-SHA256 / Ed25519 signing and verification in `scripts/perf_receipt.py` and `scripts/quality_receipt.py`; added real-weight parity harnesses for image, music, video, Whisper, and Kokoro.

### Changed

- Consolidated MoE routing into `moe_common.rs` across 13+ architectures; deduplicated `pmetal-serve` SSE assembly and wired paged prefix reuse + async decode pipelining.
- Hardened audio, speech, image, and video pipelines on Metal/MLX (`pmetal vocode` now accepts any audio format via `read_audio` up to 600 s alongside `.safetensors` mel spectrograms; FLUX.1, Wan2.1/2.2, LTX-Video, BigVGAN, Whisper, Kokoro, ACE-Music upgrades).
- Aligned 6 workspace dependency pins offline (removing 11 duplicate crates); hardened macOS release signing/notarization in `.github/workflows/release.yml`, pinned checksums in `scripts/epichord/stage.sh`, tightened Python 3.12/3.13/3.14t CI, isolated `challenges/run.py --all` in CI, wired standalone `pmetal-ffi` into version/format/clippy/test/deny checks, and replaced `shell=True` with `shlex.split` + env scrubbing in `scripts/perf_receipt.py`.

### Fixed

- Fixed C++/MLX error propagation across bridge ops, Metal 4 Q4/Q8 OOB reads and `dw_gemm` overlap, 6D LUT4/LUT6 ANE weight packing, transactional KV/SSD prefix integrity & TOCTOU races, FFI ABI leaks, and `cache_budget` recent-window alignment.
- Security & DoS hardening across `pmetal-supervisor` (`rlimits`, `kill_group_only`, secret redaction), `pmetal-mcp`, `pmetal-serve`, `pmetal-gui`, `pmetal-hub` (pickle/ZIP/SSRF/traversal), `pmetal-models` (expert offload bounds), and `pmetal plugin new`.
- Fixed ANE single-load lifecycle, DLPack/PEP 3118 buffer safety in `pmetal-py`, expert `alpha_pattern` LoRA save scaling, strict trainer checkpoint resume, offline distillation caches, GGUF/merge/MoE-alignment edge cases, `JobSpec` compile-time validation (`trybuild`), hub ref persistence, Gemma 3 lazy vision attach, and C++/rustdoc/stub drift.
- Fixed CI regressions: pre-validated JSON and `Precompiled` normalizers in `TokenizerEngine::from_bytes` to prevent `tokenizers-0.23.2` panics during `tokenizer_parse` fuzzing, allowlisted Python 3.11 PEP 688 `ExternalBuffer.__buffer__`/`__release_buffer__` in `stubtest_allowlist.txt`, and resolved GUI `warm_serve` shutdown/FQDN hangs in `inference.rs` (`fake_serve_binary` + `chat.end` ordering) and `fake_hub.py`.

## [0.10.0] - 2026-12-27

### Migration

- Use `--features product` for the full CLI, dashboard, media, distributed execution, serving and MCP. For a text server use `--no-default-features --features serve`. Plugin commands require `experimental-plugins`.
- Preserve existing checkpoints and teacher caches. Strict GPU resume and offline distillation now verify input identities. Start a fresh run or cache when an older artifact lacks the required metadata.
- JSON datasets with a custom array wrapper should use a [recognized container name](crates/pmetal-data/README.md) such as `rows`. Other arrays stay inside the example.

### Added

- Glimmer 1.5 inference accepts still images and extracted video frames through the CLI and server, with early context and memory checks.
- Performance and quality reports record workload identity, token parity and separate prefill and decode measurements. See the [implementation audit](docs/audits/implementation.md) for tested configurations and remaining limitations.

### Changed

- Parquet, Arrow and CSV readers convert only the rows requested by the caller. JSON dataset wrappers no longer copy the entire array.
- Streaming reply decoding releases confirmed byte tokens. Slow clients have bounded queues, and cancellation interrupts remote prefill.
- Training reports retained, excluded and supervised token counts. Long samples can use a separate packing row up to the configured limit.
- Reduced host memory allocations and overhead across GGUF codecs, cache planning, sequence packing, streaming parsers, distributed scheduling, hub/pickle loading, and media resampling.

### Fixed

- The CLI and Python now apply requested in-situ quantization even when a model defaults to the native engine. Python also honors per-request expert prefetch and explicit zero resident layers.
- PMetal verifies the Metal library digest before selecting a cached or packaged copy. The desktop app and Python wheel now use the same release CLI as the standalone archive.
- Streaming and JSON responses from `/v1/completions` now count cached tokens once per prompt across all prompts and choices.
- Fixed a Qwen3 4-bit decoding discrepancy where batching requests together could change the greedy token.
- A single JSON chat or preference example keeps its nested messages together.
- Text stops inside reasoning no longer end the visible HTTP response. Remote prefill checks cache geometry and completeness before installation.
- The macOS installer, manual instructions and Homebrew template use the archive layout and checksums produced by the release workflow.
- Excluded transient loss spikes from the adaptive learning-rate trend window so post-cooldown recovery is not skewed upward.

## [0.9.2] - 2026-12-25

### Added

- Use `--epichord` with `pmetal speak` for Kokoro speech synthesis or `pmetal transcribe` for Cohere transcription. The desktop app includes Epichord 0.2.0 and its Metal library. Model weights must be installed separately.

### Changed

- The desktop sidebar keeps Jobs, Chat, Servers, Models and Datasets visible. Use ⌘K to find a page or local model.

### Fixed

- Desktop diagnostics now report the CLI selected at startup. Development builds can use the installed PMetal app’s CLI when a workspace build is unavailable.
- Speech forms warn when the selected CLI lacks Epichord support.

## [0.9.1] - 2026-12-24

### Added

- Added local inference sweeps with deterministic retrieval checks, token comparisons and separate prefill and decode timings.
- Added reranking, server administration, SSD prefix caching, heterogeneous cluster planning and Metal 4 kernels.

### Fixed

- Corrected Qwen4 normalization for wrapped MLX checkpoints and sparse attention at long context lengths. Qwen4 DFlash2 now verifies one token at a time by default. Experimental block verification can diverge from greedy output.
- Corrected benchmark decode rates to exclude the first token already timed in prefill. Earlier rates for 64 tokens included one extra token.
- Hardened tokenizer loading, cache validation, training and distributed execution. Updated Python job types and chat template support.

### Changed

- Updated the bundled MLX runtime to 0.33.0 and refreshed Rust, Python and desktop dependencies.

## [0.9.0] - 2026-12-15

### Added

- **Music generation (`pmetal-music`, `pmetal compose`, `POST /v1/audio/music`).** Added the `pmetal-music` crate implementing the 4-component `ACE-Music/ACE-Music-V1-Flash` pipeline on Apple Silicon/MLX: looped Qwen3.5 LM + `Qwen3DSpark` 3-token speculative drafter (`AceMusicLm`, `qwen3_dspark`, `qwen3_next::ace_loop`, `qwen3_next_mtp`), bidirectional GDN streaming DiT (`AceMusicDit`) with `midpoint`/`ab3`/`euler` ODE solvers and APG/CFG, 48 kHz stereo spectral audio decoder (`AceMusicAudioDecoder` with Metal `SnakeBeta2d` and ISTFT kernels), and 768-frame overlapping timeline/staged execution (`AceMusicPipeline`), wired through `ComposeSpec` across CLI (`pmetal compose`), `pmetal serve --music-model`, MCP, Python (`pmetal.ComposeSpec`), TUI, and GUI.
- **Video generation (`pmetal-video`, `pmetal video`, `POST /v1/videos/generations`).** Added the `pmetal-video` crate supporting Wan2.2 (`Wan2.2-TI2V-5B`, dual-expert `Wan2.2-T2V-A14B` / `I2V-A14B` MoE), Wan2.1, and LTX-Video (`LtxVideoPipeline`, `LtxTransformer3D`, `LtxVae3D`), with UMT5-XXL quantized loading, 3D RoPE Metal kernels and `conv3d` FFI bridge op, `UniPCMultistepScheduler` / `FlowMatchEulerDiscreteScheduler`, causal 3D VAE with optional spatial tiling, staged pipeline execution, and FFmpeg MP4/MOV/MKV/WebM/GIF export, wired through `VideoSpec` across CLI (`pmetal video`), `pmetal serve --video-model`, MCP, Python (`pmetal.VideoSpec`), TUI, and GUI.
- **Image generation and super-resolution (`pmetal-image`, `pmetal image`, `pmetal upscale`, `/v1/images/*`).** Added the `pmetal-image` crate with Kandinsky ImageSR 2.0, `FLUX.1-schnell` / `FLUX.1-dev` txt2img/img2img with native CLIP-L and T5-XXL text encoders (`pmetal_image::text_encoders`), video SR, GGUF/LoRA loading, and Metal kernels, wired end-to-end through `ImageSpec` and `UpscaleSpec` across CLI (`pmetal image`, `pmetal upscale`), MCP, Python (`pmetal.ImageSpec`, `pmetal.UpscaleSpec`), TUI, HTTP serving (`--image-model`, `/v1/images/generations`, `/v1/images/edits`, `/v1/images/upscale`), and the desktop GUI (upscale UI, image compare slider, recipes, document dataset builder, and sandboxed tool chat).
- **Speech & omni backends (`WhisperAsr`, `KokoroTts`, `fish_omni`).** Added OpenAI Whisper STT (`pmetal_speech::stt::whisper`), Kokoro-82M acoustic StyleTTS2 + iSTFTNet TTS (`pmetal_speech::tts::kokoro`), Cohere Transcribe 2.0 (`cohere_asr_v2`), and `fishaudio/realtime1-mini-thinker` (`FishOmniThinker` / `FishAudioEncoder`) STT and omni thinker support in `pmetal-speech` and `pmetal-serve`.
- **Per-Layer Embedding (PLE) precision switching and SSD/NVMe streaming.** Added `--ple-precision` (`bf16`, `fp16`, `q8`, `q6`, `q4`, etc.) to `pmetal quantize` (MLX and GGUF recipes) to preserve or re-quantize PLE / n-gram tables independently of trunk bit width (`QuantizeSpec::ple_precision`, `quantize_model_with_ple`). Added `DiskEmbeddingTable` in `pmetal-runtime` and runtime `--ple-model <donor>` + `--ple-offload auto|on|off|disable` flags across `pmetal infer`, `pmetal serve`, `InferenceRunner`, `DynamicModel`, `gemma4_native`, and `qwen4_exp` (`InferSpec`, `ServeSpec`) to stream >2 GiB PLE / n-gram tables from SSD/NVMe via parallel `pread()`, swap in higher-precision donor PLE tables, or drop PLE / n-gram tables entirely with `PleOffloadMode::Disable` (`--ple-offload disable`) for table-free checkpoints and lower memory/SSD I/O.
- **Universal SSD/NVMe MoE expert packing, LFU/mlock cache, and offloading.** Upgraded `pmetal pack-experts` (`--bits 2|4|8`, `PackExpertsSpec`, `ExpertPackKind::{Gated, Plain}`, `PackedBits::Eight`) to pack split per-expert, stacked MLX (`switch_mlp` / `switch_glu`, including F16 scale normalization and cross-bit affine repacking), fused, transposed (Llama 4), interleaved (Inkling 2), and 2-projection plain (Nemotron-H) expert checkpoints. Wired `OffloadedExperts` + `prefer_expert_offload` checkpoint skipping across MoE architectures in `DynamicModel` (`Qwen3Next`, `Qwen4Exp`, `Qwen3MoE`, `DeepSeek`, `MiniCPM5-MoE`, `Gemma 4 MoE`, `Llama 4`, `Granite MoE`, `Nemotron-H MoE`, `Inkling 2 MoE`, `Mixtral`, `OLMoE`, and `GLM-4.5`). Added an O(1) arena-backed expert cache with LFU/LRU policies (`ExpertCachePolicy::{Lfu, Lru}`, `PMETAL_EXPERT_CACHE_POLICY`), `mlock` memory pinning (`PMETAL_EXPERT_CACHE_PIN`), target RAM hardware-adaptive offload planning (`offload_plan::{HardwareProfile, plan_moe_offload, AdaptiveOffloadPlan}`), and residency-biased MoE routing (`moe_routing`) wired through `InferSpec`, `ServeSpec`, and CLI.
- **Two-segment shared-prefix attention and non-copying prefix KV caching.** Added `two_segment_sdpa` Metal kernels (multi-tail batched decode and Split-K FlashDecoding tuned for Apple Silicon M1–M5) and two-segment sparse QSA in `pmetal-runtime`, immutable shared-prefix + small-step private-tail storage in `DenseLayer`, `KVCache` (`try_two_segment_attention`, `append_two_segment`, `freeze_shared_prefix`), `FusedBatchKVCache::update_and_fetch_two_segment_batched`, and `PrefixCache` prefix freezing to eliminate copy-on-write duplication of long shared prefixes across common attention, `Qwen3MoE`, `Qwen3Next`, `Qwen4Exp`, `Gemma 4`, `Llama 4`, `LFM3`, `MiniCPM5-MoE`, and `Nemotron-H`.
- **Runtime MoE top-k expansion with WYN norm rescaling and recurrent looped-depth execution.** Added `MoeRoutingOverride` and Eq. 4 "Watch Your Norms" per-token α rescaling (`route_top_k_wyn`, `topk_normalize_wyn`, `--moe-top-k`, `--moe-norm-rescale`) across `qwen3_native`, `Qwen3MoE`, `Qwen3Next`, `Qwen4Exp`, `DynamicModel`, `InferSpec`, and `ServeSpec`. Added `looped_depth` (`LoopedDepthConfig`, `LoopedDepthBridge`, `LoopedDepthRuntime`, `--loop-layers START-END:PASSES[@THRESHOLD]` or sidecar adapter path) for pure-recurrence, bridge-adapter, and Adaptive Fast Gear early-exit execution with isolated virtual KV/Mamba/Indexer slots on `Qwen4Exp`.
- **Speculative decoding upgrades and CLI PLD / thinking-budget support.** Added `Qwen4ExpMtpVerifier`, hybrid Mamba/KV rollback in `DFlashTarget::rollback_hybrid_rejected`, and adaptive draft verify width (`DFlashConfig::adaptive_draft_width`, `SpeculatorSpec::Draft::adaptive_draft_width`, `--adaptive-verify`). Moved `ThinkingBudget` into `pmetal-models` (re-exported by `pmetal-serve`, with `generate_cached_async_streaming_with`) and exposed `--pld`, `--pld-draft-tokens`, and `--thinking-budget` on `pmetal infer` (`InferSpec`, `InferenceRunner`).
- **New model architectures and modalities.** Added `Qwen4-35B-A3B` (`qwen4_moe` / `qwen4_moe_text`), Gemma 4 vision (`gemma4_vision`), Qwen3.5 vision (`qwen3_5_vision`), `DeepseekSparseIndexer` (`index_topk` DSA for DeepSeek-V3.2 / GLM-5), `Mixtral` (`mixtral`), `OLMoE` (`olmoe`), `GLM-4.5` (`glm4_moe`), `Inkling 2` (`inkling2`), `Nanbeige` (`nanbeige`), `LFM3` (`lfm3`), and `MiniCPM5-MoE` (`minicpm5_moe`).
- **Training, QAT, distributed scaling, and RL.** Added pluggable `QuantScheme` QAT (FakeQuant + STE + MoE expert QAT), `WeightContainer` and Hadamard-rotated `RotatedLloydMaxScheme` (`rot3`, `rot2.5`), VLM component LoRA scope toggles (`vision`, `projector`, `language`), hardware-aware `--auto` training planner, `RunManifest` ledger, `DiLoCo`, `ZeRO-1/2`, and `RingAttention` wired into `TrainingLoop` and CLI, `StreamedLoraTrainer` + `SafetensorsDecoderSource` orchestrator path, Metal 4 NAX LoRA backward kernels, TurboQuant KV rollouts, multi-turn RLVR (`RolloutEnvironment` and external subprocess environment), TAID distillation with chunked cut cross-entropy KL, raw document dataset ingestion plus LLM-assisted synthetic Q&A/reasoning dataset recipe, post-quantization logit-space KL validation (`pmetal quantize`), and an Unsloth/TRL-compatible Python API (`FastLanguageModel`, `FastVisionModel`, `FastModel`, `SFTTrainer`, `GRPOTrainer`).
- **Inference, caching, serving, plugins, MCP, and Seatbelt sandboxing.** Added Prompt Lookup Decoding (PLD), adaptive draft tree budget, GGUF BF16 and MoE/MLA/SSM loading, paged QSA sparse SDPA, global LRU KV cache pool, SSD sparse KV & async prefix disk spillover, split-submit expert I/O, disaggregated prefill sparse tail warm-up, DoRA and 3D batched MoE dynamic multi-LoRA adapters, thinking budgets and Anthropic adaptive thinking, auto-mode tool grammar & self-healing tool parsing, `/v1/responses` WebSocket (`responses_ws`), Ollama `/api/embed` / `/api/pull` / `/api/delete`, LAN peer discovery & proxy endpoints (`pmetal_serve::lan`), unified `ModelProfile` capabilities registry (`pmetal_core::capabilities`), `PMETAL_PLUGIN_ABI_V1` native C-ABI plugin spec/registry (`pmetal plugin new|list`), `pmetal mcp-client list|call` via `turbomcp`, `pmetal list` and `pmetal run` CLI commands, desktop GUI `cluster`, `plugins`, and `serve` pages with capability-aware forms, private web search & SSRF-guarded page reader in `pmetal-hub`, and Seatbelt-sandboxed Python/Bash execution (`sandbox_run`) in `pmetal-supervisor`.
- **Qwen4-Exp GGUF loading and `tokenizer-compat/` support.** Added GGUF loading for `Qwen4Exp` (`qwen4_exp::gguf::load_qwen4_exp_gguf`, `DynamicModel` GGUF dispatch for `qwen4exp`/`qwen4moe`), `resolve_gguf_path` and `GgufModel::tensor_file_range` in `pmetal-gguf`, and `RowEncoding::External` / `DiskEmbeddingTable::with_external_decoder` for streaming block-quantized GGUF n-gram tables. Added `tokenizer-compat/` discovery and `qwen4` pre-tokenizer support across `pmetal-data`, `pmetal tokenize`, and `InferenceRunner`, plus bounded shard-by-shard safetensors evaluation (`eval_loaded_safetensors`, `eval_module_parameters_batched`).
- **Runtime, Metal 4, and derive macros.** Added zero-copy `IOSurface` Metal buffer backing & residency sets, compiled MLX graphs, fused Metal kernels (GDN, QSA, softcap SDPA, Hadamard, 4-bit codebook GEMM/GEMV/LoRA/`ExpertLora` and NF4 dequantization, GELU-erf, AdaLN modulation, gated residual, PhiRMSNorm), `conv3d` FFI bridge op, and the `#[derive(ConfigBuilder)]` proc macro in `pmetal-core-derive` (re-exported by `pmetal-core`).

### Changed

- **SDK configuration structs and option enums are `#[non_exhaustive]` and use builders** (breaking). Public configuration structs across `pmetal-core`, `pmetal-cache`, `pmetal-data`, `pmetal-distributed`, `pmetal-distill`, `pmetal-merge`, `pmetal-models`, `pmetal-serve`, and `pmetal-trainer` (`LoraConfig`, `TrainingConfig`, `ModelConfig`, `DatasetConfig`, `FullTrainingConfig`, `DistributedTrainingConfig`, `DataLoaderConfig`, `KVCacheConfig`, `AutoDiscoveryConfig`, `DistributedConfig`, `PipelineStageConfig`, `DistillConfig`, `OfflineConfig`, `HiddenStateConfig`, `LossConfig`, `MergeConfig`, `MergeParameters`, `AccurateMergeConfig`, `GenerationConfig`, `ServeConfig`, `TrainingLoopConfig`, `GrpoConfig`, `KtoConfig`, `RlkdConfig`, `TrainingJobConfig`, `DispatchConfig`, `QLoraOrchConfig`, `QatOrchConfig`, `PretrainConfig`, `RewardModelConfig`, `EmbeddingTrainerConfig`, `MtpTrainingConfig`, `DiffusionGemmaTrainConfig`, `AdaptiveLrConfig`, `ParameterGroupConfig`, and related option enums) are now `#[non_exhaustive]`. Migration: construct Default-backed configs with `ConfigType::builder()...build()` (with `<field>_opt(Option<_>)` for optional fields and `From<ConfigTypeBuilder> for ConfigType`) or use `::new(...)` + `.with_*()` methods on required-argument configs, and include a wildcard `_` arm when matching option enums.
- **`pmetal-distributed` exposes its own opaque `PeerId` and `Multiaddr` types** (breaking). Replaced the `pub use libp2p::{Multiaddr, PeerId}` re-exports with wrapper types in `pmetal_distributed::peer` (`random`, `from_bytes`, `to_bytes`, `to_base58`, `as_str`, `is_empty`, `Display`, `FromStr`, `Serialize`/`Deserialize`) and internalized `libp2p` types (`Keypair`, `PMetalBehaviour`), isolating downstream callers from `libp2p` major version changes.
- **`pmetal-merge` takes and returns runtime `pmetal_merge::Dtype`** (breaking). Re-exported `pmetal_runtime::compat::Dtype` as `pmetal_merge::Dtype` and migrated `parse_dtype`, `patch_config_dtype`, `TensorWriter::new`, `TensorWriter::with_dtype`, and `TensorWriter::target_dtype` off `safetensors::Dtype` (`TensorLoader::tensor_dtype` remains `safetensors::Dtype` for raw header inspection).
- **CI/CD workflow efficiency and best practices.** Added granular path classification in `.github/actions/code-changed/action.yml` (`code`, `rust`, `gui`, `python`, `python_bindings`, `fuzz`); offloaded `cargo fmt --check`, Python `ruff` linting, `actionlint`, and weekly `scripts/deps-check.sh` runs onto `ubuntu-latest`; consolidated GUI and Python CI jobs, added macOS Python wheel release artifacts (`release.yml`) with GIL-enabled interpreter selection for `abi3` wheel verification, and dropped `nightly-real-weights.yml`; added `Swatinem/rust-cache` to Python wheel jobs, Bun cache to GUI/release/dependency workflows, early MLX `cache/restore` + `cache/save` in `ci.yml`, and shared `mlx-static-*` caching in `release.yml`; trimmed pull-request Python matrix to `["3.11", "3.15"]` (keeping the 3-version matrix and Python `3.14t` free-threaded build for `main` pushes, `workflow_dispatch`, and binding changes); expanded `fuzz.yml` and `just fuzz` to all 6 targets (`safetensors_header`, `jinja_chat` added) with path gating and `taiki-e/install-action` for `cargo-fuzz@0.13.2`; pinned the toolchain via `rust-toolchain.toml` (`1.100.1`), added `timeout-minutes` and `concurrency` groups, and standardized `FORCE_JAVASCRIPT_ACTIONS_TO_NODE24: true`.
- **Workspace cleanup and dependency tightening.** Pinned Rust toolchain to `1.100.1` (`rust-toolchain.toml`), extracted `pack_experts` into `pmetal-models`, consolidated integration test harnesses, gated BigVGAN GAN training behind its feature flag, gated `pmetal-data`'s `pmetal-runtime` dependency behind the default `runtime` feature for `fuzz`, pruned unused legacy modules/shims, updated workspace and GUI dependencies (`turbomcp` 4.0.0-beta.4, `serde-saphyr` 3.0, `if-addrs` 0.16, `walkdir` 3, `rand` 0.10.5, `chrono` 0.4.46, `jsonschema` 0.66, `lindera` 7.4, `cc` 1.14), and removed the obsolete `RUSTSEC-2026-0542` ignore from `deny.toml`.

### Fixed

- **Architecture, runtime, and training fixes.** Fixed `gemma4_unified_assistant` Q-only loading, Qwen3.5 GDN forward-substitution inverse NaN, `qwen3_native` MRoPE handling, MLX dtype promotion and parameter freezing propagation, GPT-OSS TurboQuant and fallible Qwen3 rollback, ANE LM handling, Metal 4 `dw_gemm` fallback, PEFT adapter path alignment, GKD/GRPO/MTP/distillation/merge edge cases, TUI training keybindings and LR modal across all training tabs, and GUI/CLI/TUI/MCP flag validation and sandbox guards.
- **Security, metadata, and documentation.** Resolved `RUSTSEC-2026-0626` and `RUSTSEC-2026-0649` (`serde_json`), tightened `crates.io` package metadata and publish checks, and refreshed crate READMEs, CLI/SDK guides (including `image`, `video`, `compose`, `plugin`, `mcp-client`, `list`, `run`), doctests, and `fuzz/README.md`.
- **Desktop GUI loss chart step history** (#52). Keyed `JobMonitor`'s subscription effect on a derived primitive `jobId`, preserved cached step history and cursors across release/re-entry, and queued concurrent step pulls so loss chart points persist across job updates.
- **VFR video upscaling frame count and HF cache repo-root resolution.** `pmetal-image` (`upscale_video_file`) now passes `-fps_mode passthrough` (falling back to `-vsync 0` on older FFmpeg) when `--fps` is unset so variable-frame-rate recordings decode without duplicating frames, and estimates expected frame count from duration when `--fps` is given. `pmetal-hub` now resolves local Hugging Face cache repository roots (`models--org--name`) directly to their cached snapshot.

Older releases (pre-`0.9.0`) are archived in [docs/changelog/CHANGELOG-pre-0.9.md](docs/changelog/CHANGELOG-pre-0.9.md).
