# pmetal-metal

Metal compute kernels and Apple Neural Engine interfaces for PMetal on Apple Silicon.

## Overview

This crate provides custom Metal shaders for the operations the tensor runtime has no op for. Dense attention, RoPE, SwiGLU, LoRA and GEMM are deliberately not here: the runtime runs them in its lazy graph, with autodiff, and a hand-written kernel for any of them measured slower than the runtime op.

It sits under the training and inference crates: `pmetal-trainer`, `pmetal-models`, `pmetal-mcp`, and `pmetal-py` depend on it, and the `pmetal` CLI reaches it through them. It needs only `pmetal-core` from the workspace. The whole crate is `cfg(target_os = "macos")`.

## Features

- **Metal 4.0 / 4.1 & MPP / NAX kernels**: cooperative `mpp::tensor_ops::matmul2d` FP16/BF16 GEMM, Q4/Q8 decode GEMV, and NAX quantized matmul (`U4`/`I4`/`U8`/`I8` on MSL 4.0+; `U2`/`I2`/`MXFP4`/`FP8` on MSL 4.1+)
- **Dynamic Metal 4 command encoding & profiling**: `Metal4CommandContext` / `Metal4ComputeEncoder` resolved via ObjC runtime reflection (no hard-linked macOS 26+ symbols), plus `TimelineProfiler` backed by `MTL4CounterHeap` with automatic Metal 3 / host fallback
- **dW GEMM**: the f32 weight-gradient GEMM the ANE trainer batches into one command buffer
- **Apple Neural Engine**: MIL 1.3 program generation, IOSurface transfer, compile-once training loop, `AneLm` inference (with pure-FP16 factored `SplitArgmaxHead`), and opt-in f16 output-sliced ANE+GPU co-execution (`ane::coexec`)
- **CPU helpers**: vDSP and cblas wrappers (`accelerate`) and NEON f16/f32 bulk conversion (`neon_convert`)
- **Device management**: thread-safe `MetalContext` with pipeline cache, typed `MetalBuffer`s over unified memory, `DeviceProperties` (`AppleGPUFamily`, `DeviceTier`, `MemoryBandwidthSource`, `supports_metal4()`, `supports_mpp()`, `batch_size_multiplier()`), residency/purgeable controls (`ResidencyPressure`, `PurgeableState`, `LatencyGuard`), and `CommandQueueExt`

## Modules

| Module | Description |
|--------|-------------|
| `context`, `buffer`, `pipeline`, `error` | Thread-safe `MetalContext`, `DeviceProperties`, `MetalBuffer`, pipeline cache, `MetalError`, residency/purgeable controls |
| `metal4_encoder` | Dynamic Metal 4 command queue, allocator, buffer, argument table, and compute encoder (`Metal4CommandContext`, `Metal4ComputeEncoder`) |
| `timeline` | `TimelineProfiler`, `StageTimer`, and `GpuCounterBackend` (`MTL4CounterHeap` on Metal 4, Metal 3 command-buffer timestamps, or host fallback) |
| `kernels` | Metal 3 `DwGemm` + `BatchedCommandBuffer` and Metal 4/MPP/NAX wrappers (`kernels::metal4_ops`: `Metal4Matmul`, `Metal4QuantGemv`, `Metal4QuantMatmul`) |
| `accelerate`, `neon_convert` | vDSP/cblas CPU helpers (RMSNorm, GEMM) and NEON f16 <-> f32 bulk conversion |
| `ane` *(feature `ane`)* | Private `AppleNeuralEngine.framework` runtime, IOSurface pool, MIL 1.3 builder, FP16 preflight scaling, LUT4/LUT6 palettization, dynamic training loop, `AneLm` + `SplitArgmaxHead` (`lm_head`), and `coexec` (`AneGpuCoExecutor`) |

### ANE Dynamic Weight Pipeline

The ANE module provides a complete training and inference pipeline using Apple's private `AppleNeuralEngine.framework` APIs. The dynamic weight pipeline compiles its training kernels once at startup and packs weights alongside activations in the IOSurface spatial dimension, so training never recompiles.

**Inference** (`ane::lm::AneLm`) runs the model's layers as a few multi-layer extend programs over a KV cache held in IOSurfaces, with int8 weights by default. The same programs handle prefill, decode and speculative verification, and they compile once: Apple's ANE service caches them for later runs.

| Kernel | Purpose |
|--------|---------|
| `projection` | One linear layer, compiled once per weight shape: the FFN down projection, the QKV and output projection backward, and the decomposed forward pass when a fused kernel doesn't fit in ANE memory |
| `sdpa_fwd` | Self-attention forward (QKV projection + SDPA + output projection) |
| `ffn_w13` | FFN forward (W1 gate + W3 up + SiLU) |
| `ffn_bwd_w2t` | FFN backward through W2 |
| `ffn_bwd_w13t` | FFN backward through W1/W3 |
| `sdpa_bwd1` | Attention backward part 1 (dV, attention probs), fused with the output projection |
| `sdpa_bwd2` | Attention backward part 2 (dQ, dK) |

## Installation

```toml
[dependencies]
pmetal-metal = "0.14"
```

## Usage

`MetalContext::global()` returns the process-wide shared context; prefer it over `new()` so device,
queue and pipeline cache are shared.

```rust,no_run
use pmetal_metal::kernels::{BatchedCommandBuffer, DwGemm};
use pmetal_metal::{BufferUsage, MetalBuffer, MetalContext, Result};

fn weight_gradient() -> Result<()> {
    let ctx = MetalContext::global()?;
    let (m, n, k) = (512, 256, 64);
    let buffer = |len| MetalBuffer::<f32>::zeros(&ctx, len, BufferUsage::Shared);
    let (a, b, c) = (buffer(m * k)?, buffer(n * k)?, buffer(m * n)?);

    // Encode `C += A @ Bᵀ` for as many gradients as needed, then wait once.
    let gemm = DwGemm::new(ctx.clone())?;
    let mut batch = BatchedCommandBuffer::new(ctx.clone())?;
    gemm.queue_gemm_accum(&mut batch, &a, &b, &c, m, n, k, 1.0, 1.0)?;
    batch.execute()
}
```

Inspecting chip properties and running CPU Accelerate / NEON helpers:

```rust,no_run
use pmetal_metal::{MetalContext, Result, accelerate};

fn inspect_and_norm() -> Result<()> {
    let ctx = MetalContext::global()?;
    let props = ctx.properties();
    println!(
        "{:?} {:?}: {:.0} GB/s (MPP={}, batch_mult={})",
        props.gpu_family,
        props.device_tier,
        props.memory_bandwidth_gbps,
        ctx.supports_mpp(),
        props.batch_size_multiplier(),
    );

    // Channel-first [D, S] RMSNorm via vDSP.
    let (dim, seq) = (4, 2);
    let x = vec![1.0f32; dim * seq];
    let w = vec![1.0f32; dim];
    let mut out = vec![0.0f32; dim * seq];
    accelerate::rmsnorm(&mut out, &x, &w, dim, seq, 1e-5);
    Ok(())
}
```

## Benchmarks

Criterion benchmarks under `crates/pmetal-metal/benches/`:

- `ane_kernels`: ANE MIL kernel execution throughput
- `vs_runtime`: Metal kernel vs. runtime comparison

## Kernels

| Kernel | Standard | Description |
|--------|----------|-------------|
| `dw_gemm` | Metal 3 | f32 weight-gradient GEMM for the ANE trainer |
| `dw_gemm_metal4` | Metal 4.0+ | MPP cooperative-tensor weight-gradient GEMM |
| `matmul_f16_metal4` (`Metal4Matmul`) | Metal 4.0+ | FP16/BF16 64×64 cooperative `mpp::tensor_ops::matmul2d` GEMM |
| `quant_gemv_metal4` (`Metal4QuantGemv`) | Metal 4.0+ | Q4/Q8 decode GEMV (FP16/BF16) |
| `quant_matmul_nax_metal4` (`Metal4QuantMatmul`) | Metal 4.0 / 4.1+ | NAX quantized matmul (`U4`/`I4`/`U8`/`I8` on 4.0+; `U2`/`I2`/`MXFP4`/`FP8` on 4.1+) |

`build.rs` auto-selects `-std=metal4.1` (`cfg(has_metal4_1)` on SDK >= 27.0) or `-std=metal4.0`
(`cfg(has_metal4)` on SDK >= 26.2) and accepts `PMETAL_PREBUILT_METALLIB` /
`PMETAL_PREBUILT_METAL4_METALLIB` to reuse precompiled shader libraries.
The AdamW update is not here: it is one fused kernel inside `pmetal-runtime`'s `AdamW`.

## Requirements

- Rust 1.95 or later
- macOS 14+ (Sonoma or later), MLX's floor
- Apple Silicon (M1/M2/M3/M4/M5)
- Metal Toolchain (via Xcode or `xcodebuild -downloadComponent MetalToolchain`)

## Feature flags

| Feature | Default | Description |
|---------|---------|-------------|
| `ane` | yes | The `ane` module (also turns on `pmetal-core/ane`). It drives the Neural Engine through Apple's private `AppleNeuralEngine.framework`; build with `default-features = false` to leave it out |

## License

MIT OR Apache-2.0
