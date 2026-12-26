"""Compare long greedy continuations across PMetal builds on a local Qwen3.5 snapshot."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import perf_receipt as perf


def run(binary, model, prompt, packed, reuse):
    env = dict(os.environ, PMETAL_RECEIPT_TRACE="1")
    for key, enabled in (("PMETAL_PACKED_GDN", packed), ("PMETAL_REUSE_PREFILL_CACHE", reuse)):
        env.pop(key, None)
        if enabled:
            env[key] = "1"
    output = subprocess.check_output([
        str(binary), "infer", "--model", str(model), "--prompt", prompt,
        "--max-tokens", "64", "--json", "--no-thinking", "--temperature", "0",
        "--top-k", "0", "--top-p", "1", "--min-p", "0", "--repetition-penalty", "1",
        "--frequency-penalty", "0", "--presence-penalty", "0",
    ], env=env)
    trace = perf.normalize_trace(json.loads(output))
    if Path(trace["model"]).resolve() != model or trace["generated_tokens"] != 64:
        raise ValueError("expected the requested local snapshot and 64 generated tokens")
    return {k: trace[k] for k in ("prompt_token_ids", "generated_token_ids", "settings", "stopped_by")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--baseline-pmetal", type=Path, required=True)
    parser.add_argument("--pmetal", type=Path, required=True)
    args = parser.parse_args()
    model = args.model.resolve(strict=True)
    baseline = args.baseline_pmetal.resolve(strict=True)
    candidate = args.pmetal.resolve(strict=True)

    def identities():
        return {
            "snapshot_sha256": perf.snapshot_identity(model),
            "baseline_sha256": hashlib.sha256(baseline.read_bytes()).hexdigest(),
            "candidate_sha256": hashlib.sha256(candidate.read_bytes()).hexdigest(),
        }

    report = identities()
    cases = []
    for repeats in (12, 204, 409, 1638):
        prompt = "The quick brown fox crossed a river on Friday. " * repeats
        prompt += " Tell a short story about the fox."
        reference = run(baseline, model, prompt, False, False)
        for packed, reuse in ((False, False), (True, False), (False, True), (True, True)):
            actual = run(candidate, model, prompt, packed, reuse)
            for field, expected in reference.items():
                if actual[field] != expected:
                    raise ValueError(f"{field} mismatch for {repeats=} {packed=} {reuse=}")
        cases.append({"prompt_tokens": len(reference["prompt_token_ids"]),
                      "generated_tokens": len(reference["generated_token_ids"]),
                      "trace_sha256": perf.compute_digest(reference)})
    if identities() != report:
        raise ValueError("checkpoint or executable changed during the comparison")
    print(json.dumps({**report, "cases": cases}, indent=2))


if __name__ == "__main__":
    main()
