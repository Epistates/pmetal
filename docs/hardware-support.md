# Apple Silicon Hardware Support

What PMetal detects about the machine, and what it does with it.

## Detection

At startup PMetal asks the device what it is; nothing is derived from the amount of installed RAM. `pmetal info` prints everything below (`--json` for scripts).

| Property | Source |
|----------|--------|
| GPU family (`Apple7` to `Apple10`) | Metal `supportsFamily` |
| Architecture generation (13 for M1 through 17 for M5) | The number in Metal's architecture name (`applegpu_g16s` is 16) |
| Device tier (`Base`, `Pro`, `Max`, `Ultra`) | The device's marketing name; Metal exposes no tier |
| GPU core count | The GPU's IO registry entry (chips are binned, so a 32-core and a 40-core M4 Max differ); the full chip's count when the registry will not say |
| ANE core count | 16, or 32 on an Ultra |
| Memory bandwidth | A GPU copy benchmark measured on this machine and cached on disk; otherwise Apple's published peak for the chip, tier and core count |
| NAX (neural accelerators in the GPU) | Generation 17 or later, on macOS 26.2 or later |
| Working-set limit | Metal's `recommendedMaxWorkingSetSize` |
| UltraFusion | An Ultra is two Max dies joined by UltraFusion |

## Chip families

| Chip family | GPU family | Arch gen | Published peak bandwidth (GB/s) | NAX |
|-------------|-----------|----------|---------------------------------|-----|
| M1 / Pro / Max / Ultra | Apple7 | 13 | 68.25 / 200 / 400 / 800 | No |
| M2 / Pro / Max / Ultra | Apple8 | 14 | 102.4 / 200 / 400 / 800 | No |
| M3 / Pro / Max / Ultra | Apple9 | 15 | 102.4 / 150 / 300 or 400 / 819.2 | No |
| M4 / Pro / Max / Ultra | Apple9 | 16 | 120 / 273 / 409.6 or 546 / 1092 | No |
| M5 / Pro / Max / Ultra | Apple10 | 17 | 153.6 / 307 / 460 or 614 / 1228 | Yes |

Where two figures are given for a Max, the lower one is the binned part. An M4 or M5 Ultra is reported as twice the bandwidth of its Max die, and a chip the table does not know gets a figure by tier alone (100, 200, 400 or 800 GB/s for Base, Pro, Max and Ultra). These are published peaks, not measurements; `pmetal info` says whether the figure it shows was measured or taken from this table.

## M5 and NAX

M5-generation GPUs (Apple10, generation 17) include neural accelerators in each GPU core, accessed through **Metal 4.0** (macOS 26.2+, MSL 4.0) and **Metal 4.1** (macOS 27.0+, MSL 4.1). PMetal pairs MLX 0.33's NAX JIT kernels (unlocked on SDK >= 26.2 while staying macOS 14.0 compatible) with native Metal 4 / NAX shaders (`quant_matmul_nax_metal4`, `matmul_f16_metal4`, `quant_gemv_metal4`, `dw_gemm_metal4`), `Metal4CommandContext`, and `MTL4CounterHeap` in `pmetal-metal`. Runtime helpers `is_nax_available()` and `enable_m5_nax_tuning()` match `MetalContext::supports_metal4()` / `supports_mpp()` and `pmetal info`. For full architectural details, see `docs/hardware/apple-silicon.md`.

## Neural Engine

The ANE path loads Apple's private `AppleNeuralEngine.framework` APIs at runtime (experimental). Whole-model inference supports `int8` and `LUT4`/`LUT6` palettized weights (`--ane-weights`), power-of-2 context bucketing (`512..=--ane-max-seq-len`), pure-FP16 factored **`SplitArgmaxHead`** (eliminating 128K–262K-vocab IOSurface transfers), and opt-in f16 output-sliced ANE+GPU co-execution (`AneGpuCoExecutor`). Training compiles once per shape with f32 CPU RMSNorm to avoid fp16 overflow.

## Benchmarking your machine

- `pmetal bench` and `pmetal bench-gen` time training and the generation loop.
- `pmetal bench-workload` runs a real cached workload (inference and a short LoRA run) and records the KV cache mode it chose.
- `pmetal bench-corpus` runs a structured kernel corpus for this device tier and can write a JSON report.
- `pmetal bench-gdn` times the Qwen3.5-family Gated DeltaNet backends on real layer shapes.

Each benchmark reads the load average when it starts and ends and prints both, so a result taken on a busy machine says so.

## Open items

- Validate the local UltraFusion pipeline planner (`pmetal info` reports its plan on Ultra machines) against real Ultra hardware.
- Check in `bench-corpus` reports from more chip generations.
