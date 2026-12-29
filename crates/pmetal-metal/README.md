# pmetal-metal

Metal GPU kernels and direct Apple Neural Engine programming for Apple Silicon.

## Overview

This crate provides custom Metal shaders for the operations the tensor runtime has no op for. Dense attention, RoPE, SwiGLU, LoRA and GEMM are deliberately not here: the runtime runs them in its lazy graph, with autodiff, and a hand-written kernel for any of them measured slower than the runtime op.

It sits under the training and inference crates: `pmetal-trainer`, `pmetal-models` and `pmetal-mcp` depend on it, and the `pmetal` CLI and `pmetal-py` reach it through them. It needs only `pmetal-core` from the workspace. The whole crate is `cfg(target_os = "macos")`.

## Features

- **dW GEMM**: the f32 weight-gradient GEMM the ANE trainer batches into one command buffer
- **Apple Neural Engine**: MIL program generation, IOSurface transfer, a compile-once training loop and the `AneLm` inference engine (prefill, decode and speculative verification on one set of kernels)
- **CPU helpers**: vDSP and cblas wrappers (`accelerate`) and NEON f16/f32 bulk conversion (`neon_convert`)
- **Device management**: a thread-safe `MetalContext` with a pipeline cache, typed `MetalBuffer`s over unified memory, `DeviceProperties` (`AppleGPUFamily`, `DeviceTier`, `MemoryBandwidthSource`, `supports_mpp()`, `batch_size_multiplier()`), and `CommandQueueExt`

## Architecture

```text
pmetal-metal/
├── src/
│   ├── lib.rs            # Public modules and prelude
│   ├── context.rs        # Thread-safe Metal device management, DeviceProperties, CommandQueueExt
│   ├── chip.rs           # Apple Silicon chip topology, bandwidth, and ANE core table (internal)
│   ├── buffer.rs         # Type-safe GPU buffer abstraction
│   ├── pipeline.rs       # Compute pipeline management
│   ├── error.rs          # MetalError and Result
│   ├── msl_layout.rs     # Metal shading language layout helpers (internal)
│   ├── accelerate.rs     # vDSP/cblas wrappers (RMSNorm, GEMM, etc.)
│   ├── neon_convert.rs   # NEON f16 <-> f32 bulk conversion
│   ├── kernels/
│   │   ├── metal/        # .metal shader source files
│   │   ├── metal4/       # Metal 4 / MPP shader source files (dw_gemm_metal4.metal)
│   │   └── *.rs          # Rust wrappers for each kernel
│   └── ane/              # Apple Neural Engine (feature-gated: `ane`)
│       ├── mod.rs            # Module root and architecture diagram
│       ├── runtime.rs        # Private API FFI (dlopen + objc2)
│       ├── iosurface.rs      # IOSurface zero-copy (fp16 + fp32)
│       ├── mil.rs            # MIL 1.3 program builder
│       ├── kernel.rs         # Weight blobs, int8 quantization, RoPE helpers
│       ├── fp16_preflight.rs # Dynamic FP16 preflight scaling
│       ├── heterogeneous.rs  # Heterogeneous ANE+GPU execution helpers
│       ├── palettize.rs      # LUT4/LUT6 weight palettization
│       ├── dynamic_kernel.rs # Dynamic weight kernel generators (training)
│       ├── dynamic_trainer/  # Compile-once training loop
│       ├── checkpoint.rs     # ANE training checkpoint persistence (internal)
│       ├── loss.rs           # Composable loss functions for the trainer
│       ├── scratch.rs        # Pre-allocated scratch pool for the backward pass
│       ├── extend.rs         # Multi-layer prefill/decode/verify kernels over an IOSurface KV cache
│       ├── lm_head.rs        # ANE LM head projection and chunking
│       └── lm.rs             # ANE text generation from a Hugging Face checkpoint
```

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
pmetal-metal = "0.11"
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

| Kernel | Memory | Description |
|--------|--------|-------------|
| `dw_gemm` | Shared | f32 weight-gradient GEMM for the ANE trainer |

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
