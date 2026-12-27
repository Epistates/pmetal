"""Validate the synthetic retrieval workload without loading a model."""

import json
import random
import runpy
import tracemalloc

build = runpy.run_path("scripts/inference_sweep.py")["retrieval_prompt"]


def reference(size, depth):
    # Recreate the seeded inputs outside the measured region. Use a complete
    # table and query it by position, independent of how the prompt is built.
    rng = random.Random(42)
    accounts = rng.sample(range(100_000, 500_000), size)
    answers = rng.sample(range(500_000, 1_000_000), size)
    rows = list(zip(accounts, answers, strict=True))
    pos = divmod(depth * (size - 1), 100)[0]
    key, answer = rows[pos]
    lines = ["Each line gives an account number and its access code."]
    lines.extend("%d=%d" % pair for pair in rows)
    lines.append("What is the access code for account %d? Reply with only the six digits." % key)
    return "\n".join(lines), str(answer), pos


def main():
    cases = [(1, 0), (2, 100), (17, 37), (511, 50), (4099, 99), (16384, 7)]
    state = random.getstate()
    peak = 0
    for size, depth in cases + list(reversed(cases)):
        expected = reference(size, depth)
        tracemalloc.start()
        try:
            got = build(size, depth)
            _, used = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        if got != expected or random.getstate() != state:
            raise AssertionError(f"retrieval mismatch or global RNG changed at {size=} {depth=}")
        peak = max(peak, used)
        del got
    print(json.dumps({"score": peak}))


if __name__ == "__main__":
    main()
