# pmetal-runtime

PMetal's tensor runtime for Apple Silicon: arrays, ops, autodiff, compiled
graphs, MLX/NAX integration, and custom Metal kernels.

## Overview

Every PMetal crate computes with the array type defined here. `InlineArray` is
a stack-allocated handle to a lazy compute graph (MLX underneath, reached
through `extern "C"` calls into this crate's own C++), with no per-op heap
allocation. MLX is an implementation detail behind the Rust API: it is kept
where it is the best choice and replaced by PMetal's own Metal kernels where
they are faster or more correct, and it never appears in the signatures of the
crates above this one.

This is the bottom of the workspace. `pmetal-native-models`, `pmetal-cache`,
`pmetal-models`, `pmetal-lora`, `pmetal-trainer`, `pmetal-distill`,
`pmetal-merge`, `pmetal-vocoder`, `pmetal-speech`, `pmetal-image`,
`pmetal-music`, `pmetal-video`, `pmetal-serve`, `pmetal-ffi`, the `pmetal` CLI,
the Python bindings, and optionally `pmetal-data` and `pmetal-distributed` all
depend on it; it depends on no other workspace crate. It wraps pinned MLX
`v0.33.0` statically by default (or as a relocatable dylib for wheels) and
inherits the workspace's `unsafe_code = "deny"` lint: only the FFI boundary
modules opt into `unsafe`.

## Features

- **Arrays and ops**: `InlineArray` with the full op set (elementwise,
  reductions, shape ops, indexing, linear algebra, random, fast attention,
  normalisation and RoPE kernels), safetensors I/O and zero-copy interop
- **Autodiff**: `value_and_grad` and `checkpoint_apply`, and `compat::checkpointed`,
  real gradient checkpointing that drops a layer's activations and recomputes them
- **Compiled graphs**: `CompiledFn` traces a Rust closure once and replays the
  fused graph on every call
- **Model-building API** (`compat`): `Array`, `Dtype`, `Module` and
  `ModuleParameters`, `Linear` (with a LoRA adapter and a packed `LinearQuant`
  as properties of the layer), embeddings, norms and activations, and the
  optimizers (`AdamW`, `AdamW8bit`, `Sgd`, `MomentumSgd`, `Lion`, `Adafactor`,
  `Muon`, `MuonAdamW`, `ScheduleFreeAdamW`)
- **Operations a model is built from** (`nn`): scaled dot-product attention with
  masks, sinks and softcapping, Gated DeltaNet (`gated_delta_update`), 4D chunkwise
  Kimi Delta Attention (`kimi_delta_attention_update`), Mamba-2 SSD (`nn::ssd`),
  cut cross-entropy, rotary embeddings at explicit positions, and MoE combine
- **MLX 0.33 NAX JIT & M5 tuning**: on macOS SDK >= 26.2, `cmake/patch_nax.cmake`
  unlocks MLX's NAX JIT preambles while keeping the macOS 14.0 deployment target;
  `inline_array::{is_nax_available, recommended_nax_env, enable_m5_nax_tuning}`
  exposes capability detection and runtime tuning
- **Custom Metal kernels & serving primitives**: Punica multi-LoRA BGMV
  (`compat::multi_lora`, `lora_bgmv_kernel`), `two_segment_sdpa` (shared-prefix +
  private-tail decode), `varlen_sdpa_kernel` (packed block-diagonal SDPA),
  single-pass DDTree GDN verification (`gdn_tree_kernel`, `gdn_packed`),
  `ngram_hash_kernel` (Qwen4 PLE), `exlr8_kernel` (EXLR8 v2/v4 trellis quant),
  `disk_embedding` (SSD/NVMe `pread` tables), and `external_linear`
  (`ExternalLinearAccelerator` hook)
- **Decoding**: `DecodeSampler` and `SamplingParams` (temperature, top-k,
  top-p, min-p, repetition, frequency and presence penalties),
  `LogitsProcessor` for constrained decoding
- **TurboQuant KV cache**: rotation-based KV quantization with attention
  computed straight from the packed cache
- **MLX-format quantization** (`mlx_quant`) with per-tensor sensitivity analysis
- **Distributed** (`distributed`): process groups and collectives over the ring
  and Thunderbolt backends
- **Error channel**: a C++ exception in an op is recorded, not fatal;
  `check_unobserved_error` and the `try_*` ops surface it as `RuntimeError`

## Installation

```toml
[dependencies]
pmetal-runtime = "0.11"
```

The first build compiles MLX (see [Building](#building)).

## Usage

```rust
use pmetal_runtime::{InlineArray, check_unobserved_error};
use pmetal_runtime::inline_array::value_and_grad;

// Ops build a lazy graph; reading a value evaluates it.
let w = InlineArray::from_f32_slice(&[1.0, 2.0, 3.0], &[3]);
let x = InlineArray::from_f32_slice(&[0.5, 0.5, 2.0], &[3]);

// loss = sum(w * x), so d loss / d w = x. The loss function sees the
// parameters first, then the inputs.
let (mut loss, mut grads) =
    value_and_grad(|a| a[0].multiply(&a[1]).sum(None), &[w], &[x]);
assert_eq!(loss.to_f32_vec(1).unwrap(), [7.5]);
assert_eq!(grads[0].to_f32_vec(3).unwrap(), [0.5, 0.5, 2.0]);

// An op that failed in C++ left an error behind; nothing did here.
check_unobserved_error().unwrap();
```

A closure traced once and replayed:

```rust
use pmetal_runtime::{CompiledFn, InlineArray};

// SwiGLU, compiled: silu(gate) * up.
let mut swiglu = CompiledFn::new(1, true, |inputs| {
    let (gate, up) = (&inputs[0], &inputs[1]);
    vec![gate.multiply(&gate.sigmoid()).multiply(up)]
})
.unwrap();

let gate = InlineArray::from_f32_slice(&[0.0, 1.0], &[2]);
let up = InlineArray::from_f32_slice(&[2.0, 2.0], &[2]);
let mut out = swiglu.call(&[&gate, &up]).unwrap();
let values = out[0].to_f32_vec(2).unwrap();
assert_eq!(values[0], 0.0);
assert!((values[1] - 1.4621172).abs() < 1e-5);
```

Checked (`try_*`) and dtype-preserving scalar ops (`scalar`, `try_ops`):

```rust
use pmetal_runtime::{InlineArray, compat::Dtype};

let a = InlineArray::from_f32_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).as_dtype(Dtype::Bfloat16.as_i32());
// `mul_scalar` constructs a peer-dtype scalar so bf16 arrays don't promote to fp32.
let scaled = a.mul_scalar(0.5);
assert_eq!(scaled.dtype(), Dtype::Bfloat16);

// `try_*` ops capture C++ exceptions in `RuntimeResult<InlineArray>`.
let bad_reshape = a.try_reshape(&[3, 3]);
assert!(bad_reshape.is_err());

let b = InlineArray::from_f32_slice(&[1.0, 0.0, 0.0, 1.0], &[2, 2]).as_dtype(Dtype::Bfloat16.as_i32());
let prod = scaled.try_matmul(&b).unwrap();
assert_eq!(prod.shape(), &[2, 2]);
```

## Modules

| Module | Description |
|--------|-------------|
| `inline_array` | `InlineArray`, its ops, autodiff, safetensors I/O, `MetalKernel`, allocator controls, `QuantizedMode`, `TemplateArg` |
| `compat` | The model-building API: `Array`, `Dtype`, `Module`, layers, LoRA, optimizers (`AdamW`, `AdamW8bit`, `Muon`, `ScheduleFreeAdamW`, ...), checkpointing |
| `nn` | Attention, gated delta rule, cut cross-entropy, rotary embeddings, MoE combine |
| `rope` | Rotary frequencies for every `rope_type` and the one rotation that applies them |
| `compile` | `CompiledFn`, a Rust closure compiled into one fused graph |
| `decode` | Samplers, penalties, prefill and the generation loop |
| `logits_processor` | `LogitsProcessor`, `LogitBias`, `AllowedTokens` |
| `turboquant`, `turboquant_dispatch` | The TurboQuant KV cache and its attention dispatch |
| `mlx_quant` | MLX-format weight quantization |
| `native_common`, `native_loader`, `native_moe`, `native_weight` | Shared KV-cache, safetensors/quant loader, MoE routing, and weight wrappers (`LayerWeight`, `QuantParams`, `EmbeddingWeight`); the 5 compiled native LLM engines live in `pmetal-native-models` |
| `gdn_chunk_kernel`, `gdn_packed`, `gdn_tree_kernel`, `hadamard`, `qsa_kernel` | Gated DeltaNet chunk/packed/tree verify, Walsh-Hadamard transform, and quantized sparse attention kernels |
| `lora_bgmv_kernel`, `two_segment_sdpa`, `varlen_sdpa_kernel`, `ngram_hash_kernel`, `exlr8_kernel` | Multi-LoRA BGMV, shared-prefix two-segment SDPA, packed varlen SDPA, Qwen4 PLE n-gram hash, and EXLR8 trellis kernels |
| `disk_embedding`, `external_linear`, `safetensors_header`, `plugin_abi` | SSD/NVMe `pread` embedding tables, external linear accelerator hook, header-only safetensors parsing, and C-ABI plugin spec (`experimental-plugins`) |
| `optimizer`, `training` | `AdamW`, `ParamClass`, `ParamSet`, and parameter groups over `InlineArray`s; language-model loss and gradient clipping |
| `distributed` | Process groups and collectives |
| `memory` | Allocator counters, system memory and the estimates the trainers size a run with |
| `metallib` | Locating and caching the `mlx.metallib` the runtime loads |
| `error`, `try_ops`, `scalar`, `dtype`, `activation_stats` | The error channel (`checked`, `check_last_error`, `clear_last_error`, `expect_runtime_errors`), `try_*` ops, dtype-safe scalar helpers, and activation telemetry |

## Native LLM Engines

The 5 compiled fast-path engines (`qwen3_native`, `gemma4_native`, `deepseek_native`,
`gpt_oss_native`, `llama4_native`) and their runnable examples (`native_generate`,
`native_prefill_bench`, `native_qwen35`) live in [`pmetal-native-models`](../pmetal-native-models):

```bash
cargo run --release -p pmetal-native-models --example native_generate -- --help
```

## Feature flags

| Feature | Default | Description |
|---------|---------|-------------|
| `metal` | yes | The Metal backend and its compiled kernels |
| `accelerate` | yes | Apple's Accelerate framework for the CPU paths |
| `experimental-plugins` | no | Enables `pub mod plugin_abi` for experimental native C-ABI plugins |
| `native-models` | no | Deprecated no-op kept for backwards compatibility; the 5 compiled native model engines moved to `pmetal-native-models` |
| `strict-errors` | no | Tests only: an op whose C++ side throws panics at that op, naming it, instead of returning a placeholder; also seeds a thread's random key from its name. Every workspace crate enables it in `[dev-dependencies]` |

## Building

The build script pins Apple Metal-cpp 27.0.1 and compiles MLX `v0.33.0` from source
(CMake, a C++ toolchain, and the Metal toolchain are required) and links it
**statically** by default. On macOS SDK >= 26.2, `cmake/patch_nax.cmake` unlocks
MLX's NAX JIT preambles while keeping `CMAKE_OSX_DEPLOYMENT_TARGET=14.0` so the
AOT `mlx.metallib` stays Metal 3.1 / macOS 14 compatible. Environment variables:

- `PMETAL_MLX_PREFIX`: caches finished MLX builds (one slot per revision, CMake recipe, and feature set)
- `PMETAL_MLX_STATIC=0`: link MLX as a shared library (faster incremental test linking)
- `PMETAL_MLX_RELOCATABLE=1`: build a relocatable `@rpath/libpmetal_mlx.dylib` (used by shared-MLX Python wheels and desktop `.app` bundles to avoid colliding with upstream `libmlx.dylib`)
- `PMETAL_MLX_LIB_DIR`: link a pre-built MLX directory instead
- `PMETAL_METALLIB_PATH`: override which `mlx.metallib` loads first

An application that outlives its build tree carries a copy of the metallib and
points the runtime at it with `metallib::locate` and `inline_array::set_metallib_path`
before its first GPU op.

## Requirements

- Rust 1.95 or later
- macOS 14 (Sonoma) or later on Apple Silicon (M1 or newer)
- Xcode command-line tools, CMake, and the Metal toolchain
  (`xcodebuild -downloadComponent MetalToolchain`)

## License

MIT OR Apache-2.0
