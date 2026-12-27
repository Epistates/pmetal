# Match LoRA targets with less allocation

Edit [the target matcher](../../crates/pmetal-lora/src/target_match.rs).
It decides which model projections receive adapters under VLM scope toggles,
PEFT dot-boundary target rules, and MoE router/expert exclusions, and maps
PEFT and legacy checkpoint tensor names to in-memory adapter keys.

From the repository root, use Python 3.11+ and the pinned Rust toolchain.

```sh
python3 challenges/run.py lora-target-match
```

The score counts requested heap bytes, including the full requested size of
each reallocation. Lower is better. The probe pre-builds its fixtures, module
index, and key sets before counting, compares every result against an
independent reference oracle, and checks that live bytes return to their
starting value after each pass.

Try eliminating temporary strings during target comparisons, canonicalization,
and PEFT or legacy key lookups. Preserve VLM scope precedence (vision, then
projector, then language), dot-boundary suffix matching, Gemma layer-variant
infix stripping, repeated `model.language_model.` replacement, `model.` trunk
prefix handling, output-layer exclusion when targets are empty (and inclusion
when explicitly named), router/expert exclusion precedence, and all six PEFT
tensor suffixes.

Use the [contributor workflow](../README.md) for a paired AptLLM comparison.
On a Mac, also run `cargo test --locked --profile ci -p pmetal-lora`.
