# Kernel Tuning

What PMetal chooses per device, and which custom Metal kernels it carries.

Dense GEMM, attention, RoPE, SwiGLU, LoRA and cross-entropy run as tensor-runtime ops in a lazy graph (with autodiff). The hand-written kernels that once covered them measured slower than those ops and were removed, so there are no per-tier tile or threadgroup tables to tune.

## Batch Size Multiplier

`DeviceProperties::batch_size_multiplier` scales a recommended batch size by tier:

| Tier | Multiplier |
|------|-----------|
| Base | 1x |
| Pro | 2x |
| Max | 4x |
| Ultra | 8x |

## Custom Metal Kernels

| Kernel | Where | Description |
|--------|-------|-------------|
| Gated DeltaNet & 4D KDA | `pmetal-runtime` (`nn::gated_delta`, `gdn_chunk_kernel`, `gdn_packed`, `gdn_tree_kernel`) | Fused GDN recurrence, batched/packed/DDTree GDN verification, and 4D chunkwise Kimi Delta Attention prefill |
| Varlen / two-segment / softcap SDPA | `pmetal-runtime` (`varlen_sdpa_kernel`, `two_segment_sdpa`, `softcap_sdpa_kernel`) | Packed mask-free varlen SDPA, shared-prefix + private-tail batched decode, and softcapped attention |
| Batched multi-LoRA BGMV | `pmetal-runtime` (`lora_bgmv_kernel`, `compat::multi_lora`) | Zero-mutation Punica-style adapter projection across heterogeneous continuous-batching rows |
| Qwen4 PLE n-gram hash | `pmetal-runtime` (`ngram_hash_kernel`) | GPU n-gram hashing for Per-Layer Embedding / Engram lookup |
| EXLR8 & codebook quant | `pmetal-runtime` (`exlr8_kernel`, `codebook_kernel`) | EXLR8 v2/v4 trellis and codebook dequant/GEMV/matmul |
| Walsh-Hadamard transform | `pmetal-runtime` (`hadamard`) | Fused Metal 3.1 FWHT for outlier smoothing before low-bit quantization |
| Quantized self-attention | `pmetal-runtime` (`qsa_kernel`) | Radix selection and sparse SDPA Metal kernels |
| TurboQuant KV attention | `pmetal-runtime` (`turboquant`, `turboquant_dispatch`) | Packed bit-level KV decode and ragged batched continuous-batching attention |
| Fused AdamW | `pmetal-runtime` (`AdamW` / `optimizer::AdamW`) | One-dispatch optimizer update over every parameter |
| Metal 4.0 / 4.1 MPP & NAX ops | `pmetal-metal` (`kernels::metal4_ops`, `DwGemm`) | `Metal4Matmul`, `Metal4QuantGemv`, `Metal4QuantMatmul`, `dw_gemm_accum_metal4`, `Metal4CommandContext`, `Metal4CounterHeap` |
| Custom kernels from Rust | `pmetal_runtime::MetalKernel` | Runs a Metal kernel source through MLX's `metal_kernel` |

Per-device choices made at runtime (not by a static tuning table): the KV cache mode (`bench-workload`), cached GPU copy bandwidth, Metal 4 / MPP availability (`MetalContext::supports_metal4()` vs `supports_mpp()`), MLX NAX detection/tuning (`is_nax_available()` / `enable_m5_nax_tuning()`), and GPU timing backend (`GpuCounterBackend`: `MTL4CounterHeap` vs Metal 3 command-buffer timestamps).

## See Also

- [Apple Silicon Support](/hardware/apple-silicon/): Hardware detection
- [Kernel Contract](/kernel-contract/): 5-gate planted-control verification harness
- [pmetal bench](/cli/bench/): Benchmark on your hardware
