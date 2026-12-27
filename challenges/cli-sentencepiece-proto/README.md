# Decode SentencePiece `tokenizer.model` files with less allocation

Edit [the SentencePiece reader](../../crates/pmetal/src/commands/gguf_export/sentencepiece.rs).
It decodes the pieces, scores, kinds and `add_dummy_prefix` flag of a protobuf
`ModelProto` so the GGUF exporter can write a Gemma or Llama 2 tokenizer.

From the repository root, use Python 3.11+ and the pinned Rust toolchain.

```sh
python3 challenges/run.py cli-sentencepiece-proto
```

The score counts requested heap bytes, including the full requested size of
each reallocation. Lower is better. The reader itself only needs `std` plus
`anyhow`; the challenge compiles a tiny [`anyhow` stand-in](anyhow_shim.rs)
(`Error`, `Result`, `anyhow!`, `bail!`, `?` conversion) so the unedited source
builds with plain `rustc`. Keep the checker, shim and probe unchanged.

Each of two independent rounds decodes roughly 4,000 seeded streams: hand-written
edge cases, Llama-style (259 specials and byte pieces plus words) and
Gemma-style (5,000+ pieces with trainer and denormalizer blobs) vocabularies,
random models with shuffled fields, unknown fields of every wire type, padded
(non-canonical) varints, NaN/infinity/subnormal scores and out-of-range kinds,
every prefix truncation of small streams, bit-flipped and spliced streams, and
random bytes. An independent protobuf wire decoder predicts every result.
Pieces must match bit for bit, and each failure must carry the exact message:
truncated, over-long varint, unknown wire type, invalid UTF-8, or no pieces.
Net live bytes must return to zero after the outcomes are dropped.

Preserve decoding of valid models, the first-error-wins ordering, last-wins
for repeated fields, the `add_dummy_prefix` default of `true`, `kind as i32`
truncation, and zero `unsafe` code.

Use the [contributor workflow](../README.md) for a paired AptLLM comparison.
On a Mac, also run `cargo test --locked --profile ci -p pmetal`.
