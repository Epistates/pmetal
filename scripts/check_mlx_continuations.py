"""Cross-check greedy PMetal text generation against full-prompt MLX-LM inference.

Use a local text checkpoint and public prompts. This is a correctness check,
not a throughput benchmark. The first forward consumes the entire prompt in
one pass. Subsequent forwards consume one token each.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import os
from importlib.metadata import version

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
import perf_receipt as perf


def reference(model, tokenizer, prompt, stops, limit):
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=True,
        add_generation_prompt=True, enable_thinking=False,
    )
    ids = list(getattr(ids, "input_ids", ids))
    cache = make_prompt_cache(model)
    tokens = mx.array([ids])
    output = []
    for _ in range(limit):
        logits = model(tokens, cache=cache)[:, -1, :]
        token = int(mx.argmax(logits, axis=-1).item())
        if token in stops:
            return ids, output, "eos"
        output.append(token)
        tokens = mx.array([[token]])
    return ids, output, "length"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--pmetal", type=Path, required=True)
    parser.add_argument("--prompt", action="append", required=True)
    parser.add_argument("--extra-stop-id", type=int, action="append", default=[])
    parser.add_argument("--max-tokens", type=int, default=48)
    args = parser.parse_args()
    if args.max_tokens <= 0:
        parser.error("max-tokens must be positive")
    path = args.model.resolve(strict=True)
    binary = args.pmetal.resolve(strict=True)
    snapshot = perf.snapshot_identity(path)
    binary_hash = hashlib.sha256(binary.read_bytes()).hexdigest()
    model, tokenizer = load(str(path))
    stops = set(tokenizer.eos_token_ids).union(args.extra_stop_id)
    cases = []
    for prompt in args.prompt:
        ids, expected, reason = reference(model, tokenizer, prompt, stops, args.max_tokens)
        raw = subprocess.check_output([
            str(binary), "infer", "--model", str(path), "--prompt", prompt,
            "--max-tokens", str(args.max_tokens), "--json", "--no-thinking",
            "--temperature", "0", "--top-k", "0", "--top-p", "1", "--min-p", "0",
            "--repetition-penalty", "1", "--frequency-penalty", "0", "--presence-penalty", "0",
        ], env={**os.environ, "PMETAL_RECEIPT_TRACE": "1"})
        trace = perf.normalize_trace(json.loads(raw))
        settings = dict(temperature=0, top_k=0, top_p=1, min_p=0, repetition_penalty=1,
                        frequency_penalty=0, presence_penalty=0, max_new_tokens=args.max_tokens,
                        stop_tokens=sorted(stops))
        if Path(trace["model"]).resolve() != path or trace["settings"] != settings:
            raise ValueError(f"checkpoint or sampling mismatch: {trace['settings']} vs {settings}")
        if ids != trace["prompt_token_ids"]:
            raise ValueError(f"prompt tokenization differs in case {len(cases)}")
        actual = trace["generated_token_ids"]
        if actual != expected or reason != trace["stopped_by"]:
            raise ValueError(f"case {len(cases)} MLX-LM {expected} ({reason}), PMetal {actual} ({trace['stopped_by']})")
        cases.append(dict(prompt=prompt, prompt_tokens=len(ids), generated_tokens=len(expected),
                          stopped_by=reason, ids_sha256=perf.compute_digest(dict(prompt=ids, output=expected))))
    if snapshot != perf.snapshot_identity(path) or binary_hash != hashlib.sha256(binary.read_bytes()).hexdigest():
        raise ValueError("checkpoint or binary changed during comparison")
    print(json.dumps(dict(snapshot_sha256=snapshot, pmetal_sha256=binary_hash,
                          mlx_lm=version("mlx-lm"), mlx=version("mlx"), settings=settings, cases=cases), indent=2))


if __name__ == "__main__":
    main()
