# pmetal dflash

Block-diffusion speculative decoding with a DFlash draft.

A compatible target such as Qwen3, Qwen3.5 or Qwen4 runs alongside a matching DFlash or DFlash 2 draft. The draft proposes a path and the target checks its predictions. Run with `--compare-greedy` to measure speed and check generated token IDs.

Qwen4 defaults to **tokenwise verification**. Each prediction uses the same target forward and cache updates as ordinary decoding. This avoids replay after a rejected proposal, but each output token still needs a target forward plus the draft overhead. Use plain inference for throughput unless benchmarks on your hardware show a gain.

For experiments, `--block-verify` checks a block together. A partial rejection on Qwen4 requires restoring recurrent state and replaying the accepted prefix. Block verification can produce different tokens from greedy decoding on quantized checkpoints.

Train a draft for your own target with [`pmetal train-draft`](/cli/train-draft/). For DFlash inside the general inference command (including the Apple Neural Engine path) see `--draft-model` on [`pmetal infer`](/cli/infer/).

## Usage

```bash
pmetal dflash \
  --target <TARGET> \
  --draft <DRAFT> \
  --prompt <PROMPT> \
  [OPTIONS]
```

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `--target` | required | Compatible target model (Hub ID or local path) |
| `--draft` | required | DFlash draft model (Hub ID or local path) |
| `-p`, `--prompt` | required | Input prompt |
| `--max-new-tokens` | `128` | Maximum tokens to generate after the prompt |
| `--temperature` | `0.0` | Sampling temperature; `0` is greedy |
| `--speculative-tokens` | the draft's `block_size` | Override the draft block size |
| `--draft-fp8` | `false` | Quantize the draft's linear weights to FP8 (E4M3) on load |
| `--tree-budget` | `0` | Verify a draft tree of this many nodes (`0` verifies one linear block). Needs a target on the native runtime; a DFlash 2 draft proposes a single path and verifies linearly |
| `--no-chat` | `false` | Skip the model's chat template and tokenize the prompt verbatim |
| `--block-verify` | `false` | Force experimental batched verification on Qwen4 |
| `--compare-greedy` | `false` | Also decode the prompt greedily, one token per forward pass, and report its speed and whether the DFlash tokens match |
| `--json` | `false` | Emit a JSON report of tokens and metrics instead of plain text |

## Examples

```bash
# Greedy decoding with a published draft
pmetal dflash \
  --target Qwen/Qwen3-4B \
  --draft z-lab/Qwen3-4B-DFlash-b16 \
  --prompt "Explain monotonic queues." \
  --max-new-tokens 256

# Check the speedup and that the tokens match plain greedy decoding
pmetal dflash \
  --target Qwen/Qwen3-4B \
  --draft z-lab/Qwen3-4B-DFlash-b16 \
  --prompt "Explain monotonic queues." \
  --compare-greedy --json
```

## Reading the comparison

The JSON report includes `verification` and both token sequences when comparing. The zero-based `first_difference.at` locates the first different token. The `top_two` probe reprocesses the shared prefix in one pass and can differ from either cached run. The `cached_greedy_top_two` field reports raw logits after replaying the original prompt and each subsequent greedy step through the mismatch. The replay runs outside the timer and checks each token against the measured baseline. A replay mismatch fails the diagnostic.

Check `greedy.identical` before interpreting `greedy.speedup`. Both rates include prompt prefill. Use the same prompt and generation limit when comparing drafts.

For a linear block of eight tokens, the first token is already known and the draft proposes seven tokens. `total_drafted` counts those proposals. `total_accepted` counts matching proposals kept in the output, excluding the stop token and anything beyond the generation limit. Their ratio is `acceptance_rate`. Each entry in `acceptance_lengths` includes any extra token the target supplied in that step.

## See Also

- [pmetal train-draft](/cli/train-draft/): Train a DFlash draft checkpoint
- [pmetal infer](/cli/infer/): Speculative decoding options in the general inference command
