# PMetal Fuzz Targets

This standalone Cargo workspace hosts `cargo-fuzz` (libFuzzer) harnesses for PMetal's untrusted binary parsers and quantization codecs.

## Targets

| Target | Crate | What it exercises |
|--------|-------|-------------------|
| `gguf_reader` | `pmetal-gguf` | Untrusted GGUF header, metadata KV, and tensor info parsing (`GgufContent::read`) |
| `gguf_dequant` | `pmetal-gguf` | Block dequantization across GGUF quantization types |
| `gguf_quantize` | `pmetal-gguf` | Block quantization / round-trip handling on arbitrary float inputs |
| `torch_pickle` | `pmetal-hub` | Restricted PyTorch `.pt` / `.bin` pickle unpickler (`pmetal_hub::torch`) |

## Prerequisites

```sh
rustup toolchain install nightly
cargo install --locked cargo-fuzz
```

## Running

Run all 4 targets via `just` (default 90 seconds per target, mirroring `.github/workflows/fuzz.yml`):

```sh
just fuzz
just fuzz 120
```

Or run an individual target directly from the repository root:

```sh
cargo +nightly fuzz run gguf_reader -- -max_total_time=120
cargo +nightly fuzz run gguf_dequant -- -max_total_time=90
cargo +nightly fuzz run gguf_quantize -- -max_total_time=90
cargo +nightly fuzz run torch_pickle -- -max_total_time=90
```
