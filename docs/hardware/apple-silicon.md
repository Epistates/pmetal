# Apple Silicon Support

Hardware detection, chip generations, and the Neural Engine.

PMetal detects your Apple Silicon hardware at startup and chooses its paths accordingly. macOS 14 or later is required.

## Chip Generations

| Chip family | GPU family | Arch gen | NAX | Notes |
|-------------|-----------|----------|-----|-------|
| M1 / Pro / Max / Ultra | Apple7 | 13 | No | |
| M2 / Pro / Max / Ultra | Apple8 | 14 | No | |
| M3 / Pro / Max / Ultra | Apple9 | 15 | No | Dynamic caching |
| M4 / Pro / Max / Ultra | Apple9 | 16 | No | Dynamic caching |
| **M5 / Pro / Max / Ultra** | **Apple10** | **17** | **Yes** | Needs macOS 26.2 or later for NAX |

An Ultra is two Max dies joined by UltraFusion, with 32 Neural Engine cores; every other chip reports 16. GPU core counts are read from the device, so binned parts are reported as they are. Published peak memory bandwidth per chip is in [Hardware Support](/hardware-support/).

## Auto-Detection

PMetal detects at startup:

- **GPU family** (Apple7 to Apple10) and architecture generation
- **Device tier** (Base, Pro, Max, Ultra)
- **GPU core count**
- **ANE core count** and availability
- **Memory bandwidth** (measured by a cached GPU copy benchmark, else Apple's published peak)
- **NAX** (generation 17 or later, macOS 26.2 or later)
- **Metal features** (dynamic caching, mesh shaders)
- **UltraFusion topology**

Use `pmetal info` to display all detected hardware properties. On UltraFusion machines it also reports the local same-process executor plan: per-die resource slices and the number of in-memory pipeline stages.

Use `pmetal bench-corpus` to collect a comparable kernel report for the current machine, and `pmetal bench-workload` for a fast end-to-end regression loop (inference plus a short LoRA run on a cached model and dataset; it records the KV cache mode chosen on the machine).

Across Apple7 to Apple10 GPUs, PMetal runs dense GEMM, attention, RoPE, SwiGLU and LoRA as tensor-runtime ops. M1 to M4 are first-class paths, not fallbacks.

## GPU Memory

MLX keeps the GPU buffers it frees for reuse, a cache it fills up to its whole memory limit by default (about 121 GB on a 128 GB Mac). Work whose shapes vary, such as requests of every length, recordings or batches, leaves buffers that nothing later fits, so that cache only grows: one speech fine-tune reached 110 GB on a 0.6B model. PMetal bounds it:

- by default, to a tenth of the device's recommended working set (about 10 GB on a 128 GB Mac, 1.2 GB on a 16 GB one);
- [`pmetal serve`](/cli/serve/) keeps 256 MB (`--cache-limit`), since a server holds its models and runs all day;
- speech fine-tuning keeps 1 GB while it prepares its recordings and trains.

`PMETAL_CACHE_LIMIT_MB` sets the default for every command (megabytes, or `unbounded` for MLX's own limit), and `pmetal serve --cache-limit` overrides it. In the SDK, `pmetal_runtime::memory::set_buffer_cache_limit` sets the limit, and a limit set there always stands; `usize::MAX` leaves the cache unbounded. A larger limit can be a little faster for work that reuses the same large buffers step after step, such as training on batches of one fixed length.

## M5: NAX & Metal 4.0 / 4.1 / MPP

M5-generation GPUs (Apple10, arch gen 17) include neural accelerators in each GPU core accessed via Metal 4 / Metal Performance Primitives:

- **MSL 4.0 vs 4.1**: `pmetal-metal/build.rs` auto-targets `-std=metal4.1` (`cfg(has_metal4_1)`, macOS 27.0+) or `-std=metal4.0` (`cfg(has_metal4)`, macOS 26.2+), compiling `dw_gemm_metal4`, `matmul_f16_metal4`, `quant_gemv_metal4`, and `quant_matmul_nax_metal4` (`U4`/`I4`/`U8`/`I8` on 4.0+; `U2`/`I2`/`MXFP4`/`FP8` on 4.1+).
- **Runtime-reflected Metal 4 encoding & profiling**: `Metal4CommandContext` (`MTL4CommandQueue`, `MTL4CommandAllocator`, `MTL4ArgumentTable`) and `MTL4CounterHeap` in `pmetal-metal` resolve dynamically via ObjC reflection (no hard-linked macOS 26+ symbols), with automatic Metal 3 / host fallback. `pmetal_models::metal4_dispatch` provides the optional `ExternalLinearAccelerator` hook.
- **MLX 0.33 NAX JIT unlock**: `crates/pmetal-runtime/cmake/patch_nax.cmake` enables MLX's NAX JIT preambles on SDK >= 26.2 while keeping `CMAKE_OSX_DEPLOYMENT_TARGET=14.0` (AOT `mlx.metallib` stays Metal 3.1 compatible). `pmetal_runtime::inline_array::{is_nax_available, enable_m5_nax_tuning}` exposes detection and tuning (`MLX_ENABLE_INT8_QMM=1`, `MLX_METAL_FAST_SYNCH=1`).
- **Capability gates**: `MetalContext::supports_metal4()` and `supports_mpp()` agree with `pmetal info` and the runtime NAX gate.

## ANE (Apple Neural Engine)

PMetal's ANE pipeline uses Apple's private `AppleNeuralEngine.framework` APIs (experimental):

- **Training** (`train --ane`): compile-once kernels packing weights alongside activations in IOSurfaces; oversized layers fall back to per-projection kernels, with f32 CPU RMSNorm to prevent fp16 overflow.
- **Inference** (`infer --ane`, `serve --ane`): multi-layer programs over an IOSurface KV cache with `int8` and `LUT4`/`LUT6` palettized weights (`--ane-weights`), dynamic FP16 preflight scaling, and power-of-2 bucketing (`512..=--ane-max-seq-len`). Tokens run through the standard GPU sampling controls.
- **Pure-FP16 `SplitArgmaxHead` (`ane::lm_head`)**: chunked vocab projection + in-graph factored `G × B` (`B = 128`) argmax eliminates 128K–262K-vocab logit IOSurface transfers.
- **ANE+GPU co-execution (`ane::coexec`)**: opt-in f16 output-sliced `AneGpuCoExecutor` runs disjoint slices concurrently with `MTLSharedEvent` sync, automatic poisoned-surface quarantine, and ANE fallback.
- **IOSurface zero-copy**: shared memory surfaces for CPU-ANE transfer.

## See Also

- [Kernel Tuning](/hardware/kernel-tuning/): What is tuned per device
- [pmetal info](/cli/info/): View your hardware info
