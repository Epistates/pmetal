# PMetal Fuzz Targets

This standalone Cargo workspace hosts `cargo-fuzz` (libFuzzer) harnesses for PMetal's untrusted binary parsers, wire framing, chat template engine, serving stream parsers, and quantization codecs.

## Targets

| Target | Crate | What it exercises |
|--------|-------|-------------------|
| `gguf_reader` | `pmetal-gguf` | Untrusted GGUF header, metadata KV, and tensor info parsing (`GgufContent::read`) |
| `gguf_dequant` | `pmetal-gguf` | Block dequantization across GGUF quantization types |
| `gguf_quantize` | `pmetal-gguf` | Block quantization / round-trip handling on arbitrary float inputs |
| `torch_pickle` | `pmetal-core` | Restricted PyTorch `.pt`/`.bin` pickle unpickler and in-memory ZIP/ZIP64 container parser (`pmetal-core/src/torch/zip.rs`; re-exported via `pmetal-hub::torch`) |
| `safetensors_header` | `safetensors` | Raw safetensors metadata header parsing |
| `safetensors_index` | `pmetal-core` | Sharded `model.safetensors.index.json` parsing, traversal guard (`is_safe_relative_path`), dtype table, and round-trip serialization |
| `jinja_chat` | `pmetal-data` | Jinja chat templates with `tools`, `enable_thinking`, `add_generation_prompt`, and fuel/output-byte DoS bounds (`MAX_RENDER_OUTPUT_BYTES`) |
| `serve_stream` | `pmetal-serve` | JSON payload/SSE `data:` framing, `StopFilter` chunk-boundary matching, and `ToolFormat`/`ToolScanner` streaming state machine |
| `distributed_wire` | `pmetal-distributed` | `EpochEnvelope` wire header decoding, `LinkEpoch` staleness checks, and `frame_bytes`/`unframe_bytes` round-trips |
| `tokenizer_parse` | `pmetal-data`, `pmetal-gguf` | `Tokenizer::from_bytes` + bounded encode/decode and GGUF-embedded SentencePiece/BPE reconstruction (`GgufContent::read` -> `gguf_tokenizer::build_tokenizer`) |

Linux-compatible harnesses (`torch_pickle`, `serve_stream`, `distributed_wire`) include pure-`std`
source modules via `#[path = ...]` so they fuzz on `ubuntu-latest` without MLX, Metal, or `libp2p`.

## Prerequisites

```sh
rustup toolchain install nightly
cargo install --locked cargo-fuzz
```

## Running

Run all 10 targets via `just` (default 90 seconds per target):

```sh
just fuzz
just fuzz 120
```

Or run any single target from the table above:

```sh
cargo +nightly fuzz run <target> -- -max_total_time=90
```

## CI & Nightly Campaign

`.github/workflows/fuzz.yml` runs all 10 targets with cached `fuzz/corpus/` persistence (and 7-day
`fuzz-crash-artifacts` upload on failure):

- `pull_request`: 15 s/target
- `push` to `main`: 30 s/target
- `workflow_dispatch`: configurable `duration` (default 90 s/target)
- Nightly `schedule` (`23 3 * * *` UTC): 180 s × 10 targets (30 min)
