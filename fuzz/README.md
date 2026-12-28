# PMetal Fuzz Targets

This standalone Cargo workspace hosts `cargo-fuzz` (libFuzzer) harnesses for PMetal's untrusted binary parsers, wire framing, chat template engine, serving stream parsers, and quantization codecs.

## Targets

| Target | Crate | What it exercises |
|--------|-------|-------------------|
| `gguf_reader` | `pmetal-gguf` | Untrusted GGUF header, metadata KV, and tensor info parsing (`GgufContent::read`) |
| `gguf_dequant` | `pmetal-gguf` | Block dequantization across GGUF quantization types |
| `gguf_quantize` | `pmetal-gguf` | Block quantization / round-trip handling on arbitrary float inputs |
| `torch_pickle` | `pmetal-hub` | Restricted PyTorch `.pt`/`.bin` pickle unpickler and in-memory ZIP/ZIP64 container parser (`StoredZip::parse`) |
| `safetensors_header` | `safetensors` | Raw safetensors metadata header parsing |
| `safetensors_index` | `pmetal-core` | Sharded `model.safetensors.index.json` parsing, traversal guard (`is_safe_relative_path`), dtype table, and round-trip serialization |
| `jinja_chat` | `pmetal-data` | Jinja chat templates with `tools`, `enable_thinking`, `add_generation_prompt`, and fuel/output-byte DoS bounds (`MAX_RENDER_OUTPUT_BYTES`) |
| `serve_stream` | `pmetal-serve` | JSON payload/SSE `data:` framing, `StopFilter` chunk-boundary matching, and `ToolFormat`/`ToolScanner` streaming state machine |
| `distributed_wire` | `pmetal-distributed` | `EpochEnvelope` wire header decoding, `LinkEpoch` staleness checks, and `frame_bytes`/`unframe_bytes` round-trips |
| `tokenizer_parse` | `pmetal-data` | `Tokenizer::from_bytes` + bounded encode/decode and GGUF-embedded SentencePiece/BPE reconstruction (`gguf_tokenizer::build_tokenizer`) |

## Prerequisites

```sh
rustup toolchain install nightly
cargo install --locked cargo-fuzz
```

## Running

Run all targets via `just` (default 90 seconds per target, mirroring `.github/workflows/fuzz.yml`):

```sh
just fuzz
just fuzz 120
```

Or run an individual target directly from the repository root:

```sh
cargo +nightly fuzz run gguf_reader -- -max_total_time=120
cargo +nightly fuzz run torch_pickle -- -max_total_time=90
cargo +nightly fuzz run safetensors_index -- -max_total_time=90
cargo +nightly fuzz run jinja_chat -- -max_total_time=90
cargo +nightly fuzz run serve_stream -- -max_total_time=90
cargo +nightly fuzz run distributed_wire -- -max_total_time=90
cargo +nightly fuzz run tokenizer_parse -- -max_total_time=90
```

## CI & Nightly Campaign

`.github/workflows/fuzz.yml` runs on pushes, pull requests (15 s/target), manual `workflow_dispatch`, and a nightly scheduled 30-minute campaign (180 s x 10 targets) with cached `fuzz/corpus/` persistence.
