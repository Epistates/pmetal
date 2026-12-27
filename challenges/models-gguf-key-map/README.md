# Map GGUF and Hugging Face tensor names with less allocation

Edit [the pure-std key map](../../crates/pmetal-models/src/gguf_key_map.rs).
It converts llama.cpp tensor names such as `blk.0.attn_q.weight` to Hugging
Face names such as `model.layers.0.self_attn.q_proj.weight` and back, for the
generic Llama / Qwen / DeepSeek / MoE layout and for the Gemma 2, 3 and 4 norm
layout. `WeightLoader` in `weight_format.rs` delegates to it.

From the repository root, use Python 3.11+ and the pinned Rust toolchain.

```sh
python3 challenges/run.py models-gguf-key-map
```

The score counts requested heap bytes of the four public functions
(`gguf_to_hf_name`, `gguf_to_hf_name_gemma`, `hf_to_gguf_name`,
`hf_to_gguf_name_gemma`), including the full requested size of each
reallocation. Lower is better. The probe runs two independent rounds over
more than 5,000 names each: Llama, Mistral, Qwen2 (biases), Qwen3 (Q/K norm),
Gemma 2/3/4 (four norms, `layer_output_scale`), DeepSeek (MLA, routed and
shared experts), per-expert and stacked MoE tensors, vision and audio towers,
plus PRNG-mutated names (truncations, odd layer indices such as `+7`, `007`,
`18446744073709551616`, double dots, bias/weight swaps, long and unicode
suffixes). Every output is compared with an independent table-driven oracle,
and the probe asserts zero net live-byte delta after the outputs are dropped.

Preserve exact outputs for every input (including the quirk that a bias is
mapped only when its weight maps, and that `usize` layer parsing accepts a
leading `+`), the public function signatures, and zero `unsafe` code.

Use the [contributor workflow](../README.md) for a paired AptLLM comparison.
On a Mac, also run `cargo test --locked --profile ci -p pmetal-models gguf`.
