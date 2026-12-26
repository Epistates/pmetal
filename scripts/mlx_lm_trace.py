#!/usr/bin/env python3
"""Emit a greedy MLX-LM chat trace for perf_receipt.py. Use public prompts only."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--extra-stop-id", type=int, action="append", default=[])
    args = parser.parse_args()
    if args.max_tokens < 1 or not Path(args.model).is_dir():
        parser.error("provide a local checkpoint and a positive token limit")
    start = perf_counter()
    model, tokenizer = load(args.model)
    for token in args.extra_stop_id:
        if not 0 <= token < len(tokenizer):
            parser.error("extra stop token outside the vocabulary")
        tokenizer.add_eos_token(str(token))
    loaded = perf_counter()
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        add_generation_prompt=True, enable_thinking=False, tokenize=True,
    )
    if hasattr(prompt, "input_ids"):
        prompt = prompt.input_ids
    ids = []
    first = None
    reason = None
    begin = perf_counter()
    for response in stream_generate(
        model, tokenizer, prompt=list(prompt),
        max_tokens=args.max_tokens, sampler=make_sampler(temp=0),
    ):
        if first is None:
            first = perf_counter()
        if response.finish_reason == "stop":
            reason = "eos"
        else:
            ids.append(int(response.token))
            reason = response.finish_reason
    end = perf_counter()
    if first is None or not ids or reason not in ("length", "eos"):
        raise RuntimeError("empty or incomplete MLX-LM response")
    print(json.dumps({
        "engine_build": f"mlx-lm {version('mlx-lm')} mlx {version('mlx')}",
        "model": args.model, "prompt_token_ids": list(prompt), "prompt_tokens": len(prompt),
        "generated_token_ids": ids, "generated_tokens": len(ids), "stopped_by": reason,
        "settings": {
            "temperature": 0, "top_p": 1, "top_k": 0, "min_p": 0,
            "repetition_penalty": 1, "frequency_penalty": 0, "presence_penalty": 0,
            "max_new_tokens": args.max_tokens, "stop_tokens": sorted(tokenizer.eos_token_ids),
        },
        "model_load_seconds": loaded - start, "seconds": end - first,
        "time_to_first_token_seconds": first - begin,
    }, allow_nan=False))


if __name__ == "__main__":
    main()
