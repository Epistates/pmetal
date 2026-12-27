"""Measure peak traced Python heap bytes for scripts/perf_receipt.py offline."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import tracemalloc
from pathlib import Path
from typing import Any


SCRIPT_PATH = Path("scripts/perf_receipt.py")
SNAP_A = hashlib.sha256(b"snapshot-fixture-v1").hexdigest()
SNAP_B = hashlib.sha256(b"snapshot-fixture-v2").hexdigest()
GIT_SHA = "0" * 40
DARWIN_HW = {"system": "Darwin", "machine": "arm64"}


def load_module():
    spec = importlib.util.spec_from_file_location("perf_receipt", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load {SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_trace(
    *,
    prompt_ids: list[int] | None = None,
    gen_ids: list[int] | None = None,
    model: str = "models/qwen3-test",
    engine_build: str = "pmetal-0.10.0-test",
    snapshot_sha256: str | None = SNAP_A,
    temperature: float = 0,
    top_k: int = 0,
    max_new_tokens: int = 16,
    stopped_by: str = "eos",
    seconds: float = 0.5,
    ttft: float = 0.05,
    load_s: float = 1.2,
) -> dict[str, Any]:
    pids = list(prompt_ids) if prompt_ids is not None else [1, 10, 20, 30, 40]
    gids = list(gen_ids) if gen_ids is not None else [101, 102, 103, 104, 105, 106, 2]
    trace: dict[str, Any] = {
        "prompt_token_ids": pids,
        "prompt_tokens": len(pids),
        "generated_token_ids": gids,
        "generated_tokens": len(gids),
        "model": model,
        "engine_build": engine_build,
        "settings": {
            "temperature": temperature,
            "top_p": 1.0,
            "min_p": 0.0,
            "frequency_penalty": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
            "top_k": top_k,
            "stop_tokens": [2, 151645],
            "max_new_tokens": max_new_tokens,
        },
        "stopped_by": stopped_by,
        "seconds": seconds,
        "time_to_first_token_seconds": ttft,
        "model_load_seconds": load_s,
    }
    if snapshot_sha256 is not None:
        trace["snapshot_sha256"] = snapshot_sha256
    return trace


def make_trials(
    mod,
    pairs: int = 6,
    *,
    a_times: list[float] | None = None,
    b_times: list[float] | None = None,
    gen_ids_b: list[int] | None = None,
    snapshot_b: str | None = SNAP_A,
    include_host_samples: bool = True,
) -> list[dict[str, Any]]:
    schedule = ["A", "B", *mod.abba_schedule(pairs)]
    defaults_a = [20.0 + ((i % 4) - 1.5) * 0.2 for i in range(2 * pairs + 1)]
    defaults_b = [10.0 + ((i % 4) - 1.5) * 0.1 for i in range(2 * pairs + 1)]
    ta = list(a_times) if a_times is not None else defaults_a
    tb = list(b_times) if b_times is not None else defaults_b
    idx = {"A": 0, "B": 0}
    trials: list[dict[str, Any]] = []
    for slot in schedule:
        pos = idx[slot]
        idx[slot] += 1
        elapsed = ta[pos] if slot == "A" else tb[pos]
        trace = make_trace(
            gen_ids=gen_ids_b if slot == "B" else None,
            snapshot_sha256=SNAP_A if slot == "A" else snapshot_b,
            seconds=elapsed / 40.0,
            ttft=elapsed / 400.0,
            load_s=1.25,
        )
        row: dict[str, Any] = {
            "slot": slot,
            "elapsed_ms": elapsed,
            "trace": trace,
        }
        if include_host_samples:
            # First sample can be busy; settling gate checks the final sample.
            row["host_samples"] = [
                {"cpu_core_percent": 310.0, "gpu_percent": 55, "pressure_level": 1},
                {"cpu_core_percent": 38.5, "gpu_percent": 4, "pressure_level": 1},
            ]
        trials.append(row)
    return trials


def expect_value_error(fn, label: str) -> None:
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"expected ValueError for {label}")


def verify_qualification_oracle(mod) -> None:
    # 1. Built-in self-test (suppress its stdout so check.py emits clean JSON).
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = mod.run_self_test()
    assert rc == 0 and "OK" in buf.getvalue(), "run_self_test failed"

    # 2. Schedule, canonical JSON, and summary math checks.
    assert mod.abba_schedule(6) == ["A", "B", "B", "A"] * 6
    expect_value_error(lambda: mod.abba_schedule(0), "abba_schedule(0)")
    assert mod.canonical_json_bytes({"b": 1, "a": 2}) == b'{"a":2,"b":1}'
    expect_value_error(
        lambda: mod.canonical_json_bytes({"x": float("nan")}),
        "canonical_json_bytes NaN",
    )
    assert abs(mod.percentile([1.0, 2.0, 3.0, 4.0], 0.5) - 2.5) < 1e-12
    assert abs(mod.percentile([10.0, 20.0, 30.0], 0.25) - 15.0) < 1e-12
    stats = mod.summarize_samples([1.0, 2.0, 3.0, 4.0])
    assert stats == {
        "count": 4,
        "min_ms": 1.0,
        "max_ms": 4.0,
        "median_ms": 2.5,
        "q1_ms": 1.75,
        "q3_ms": 3.25,
        "iqr_ms": 1.5,
    }, stats

    # 3. Idle-host telemetry gate boundary checks.
    assert mod.host_ready({"cpu_core_percent": 42.5, "gpu_percent": 5, "pressure_level": 1})
    assert mod.host_ready({"cpu_core_percent": 250, "gpu_percent": 30, "pressure_level": 1})
    for bad in (
        None,
        {},
        {"cpu_core_percent": 10, "gpu_percent": 5, "pressure_level": 1, "incomplete": True},
        {"cpu_core_percent": 250.1, "gpu_percent": 5, "pressure_level": 1},
        {"cpu_core_percent": -0.1, "gpu_percent": 5, "pressure_level": 1},
        {"cpu_core_percent": True, "gpu_percent": 5, "pressure_level": 1},
        {"cpu_core_percent": 10, "gpu_percent": 31, "pressure_level": 1},
        {"cpu_core_percent": 10, "gpu_percent": True, "pressure_level": 1},
        {"cpu_core_percent": 10, "gpu_percent": 5, "pressure_level": 2},
        {"cpu_core_percent": 10, "gpu_percent": 5, "pressure_level": True},
        {"cpu_core_percent": 10, "gpu_percent": 5, "pressure_level": 1.0},
    ):
        assert mod.host_ready(bad) is False, f"host_ready accepted {bad!r}"

    # 4. Valid 26-trial ABBA measured receipt qualifies cleanly.
    trials = make_trials(mod, pairs=6)
    receipt = mod.score_trials("decode_bench", trials, 1.15, git_sha=GIT_SHA, hardware=DARWIN_HW)
    assert receipt["schema"] == "pmetal.perf_receipt.v3"
    assert receipt["source"] == "measured"
    assert len(receipt["trials"]) == 26
    assert receipt["comparison"]["token_sha256_parity"] is True
    assert receipt["comparison"]["passed"] is True
    assert receipt["comparison"]["paired_wall"]["ci95"][0] >= 1.15
    assert receipt["comparison"]["seconds"] is not None
    assert mod.verify_receipt(receipt) is True
    assert mod.qualifies(receipt) is True

    # 5. Tamper rejection (both unsigned and re-signed forged derived fields).
    forged = json.loads(json.dumps(receipt))
    forged["comparison"]["speedup_ratio"] = 99.0
    assert mod.verify_receipt(forged) is False
    assert mod.qualifies(forged) is False
    forged_body = {k: v for k, v in forged.items() if k != "receipt_sha256"}
    forged["receipt_sha256"] = mod.compute_digest(forged_body)
    assert mod.verify_receipt(forged) is True
    assert mod.qualifies(forged) is False

    forged_trial = json.loads(json.dumps(receipt))
    forged_trial["trials"][2]["elapsed_ms"] = 50.0
    ft_body = {k: v for k, v in forged_trial.items() if k != "receipt_sha256"}
    forged_trial["receipt_sha256"] = mod.compute_digest(ft_body)
    assert mod.verify_receipt(forged_trial) is True
    assert mod.qualifies(forged_trial) is False

    # 6. Manual/imported receipts can never qualify.
    tok_sha = hashlib.sha256(b"manual-tokens").hexdigest()
    manual = mod.build_receipt(
        name="manual_only",
        baseline_ms=[20.0, 20.0, 20.0, 20.0],
        candidate_ms=[10.0, 10.0, 10.0, 10.0],
        schedule=mod.abba_schedule(2),
        baseline_token_sha256=tok_sha,
        candidate_token_sha256=tok_sha,
        min_speedup=1.2,
        git_sha=GIT_SHA,
        hardware=DARWIN_HW,
    )
    assert manual["source"] == "imported"
    assert mod.verify_receipt(manual) is True
    assert manual["comparison"]["passed"] is False
    assert mod.qualifies(manual) is False

    # 7. Token parity mismatch fails qualification even when faster.
    bad_parity_trials = make_trials(mod, pairs=6, gen_ids_b=[201, 202, 203, 204, 205, 206, 2])
    bad_parity = mod.score_trials(
        "parity_fail", bad_parity_trials, 1.15, git_sha=GIT_SHA, hardware=DARWIN_HW
    )
    assert bad_parity["comparison"]["token_sha256_parity"] is False
    assert bad_parity["comparison"]["passed"] is False
    assert mod.verify_receipt(bad_parity) is True
    assert mod.qualifies(bad_parity) is False

    # 8. Idle-gate failure on even a single trial fails qualification.
    noisy_trials = make_trials(mod, pairs=6)
    noisy_trials[13]["host_samples"] = [
        {"cpu_core_percent": 35.0, "gpu_percent": 31, "pressure_level": 1}
    ]
    noisy = mod.score_trials(
        "noisy_host", noisy_trials, 1.15, git_sha=GIT_SHA, hardware=DARWIN_HW
    )
    assert noisy["comparison"]["passed"] is False
    assert mod.qualifies(noisy) is False

    missing_hs = make_trials(mod, pairs=6)
    del missing_hs[0]["host_samples"]
    assert mod.qualifies(
        mod.score_trials("missing_hs", missing_hs, 1.15, git_sha=GIT_SHA, hardware=DARWIN_HW)
    ) is False

    # 9. Short schedule (< 26 trials), missing snapshot digest, min_speedup < 1.0, and wide CI95.
    short_receipt = mod.score_trials(
        "too_short", make_trials(mod, pairs=5), 1.15, git_sha=GIT_SHA, hardware=DARWIN_HW
    )
    assert len(short_receipt["trials"]) == 22
    assert short_receipt["comparison"]["paired_wall"]["ci95"] is None
    assert mod.qualifies(short_receipt) is False

    no_snap = make_trials(mod, pairs=6, snapshot_b=None)
    for row in no_snap:
        row["trace"].pop("snapshot_sha256", None)
    assert mod.qualifies(
        mod.score_trials("no_snap", no_snap, 1.15, git_sha=GIT_SHA, hardware=DARWIN_HW)
    ) is False

    sub_one = mod.score_trials(
        "sub_one", make_trials(mod, pairs=6), 0.9, git_sha=GIT_SHA, hardware=DARWIN_HW
    )
    assert mod.qualifies(sub_one) is False

    weak_b = [10.0] * 11 + [25.0, 25.0]
    weak_receipt = mod.score_trials(
        "weak_ci",
        make_trials(mod, pairs=6, b_times=weak_b),
        1.15,
        git_sha=GIT_SHA,
        hardware=DARWIN_HW,
    )
    assert weak_receipt["comparison"]["speedup_ratio"] > 1.5
    assert weak_receipt["comparison"]["paired_wall"]["ci95"][0] < 1.0
    assert weak_receipt["comparison"]["passed"] is False
    assert mod.qualifies(weak_receipt) is False

    # 10. Trace and schedule integrity rejections inside score_trials.
    swapped = make_trials(mod, pairs=6)
    swapped[2], swapped[3] = swapped[3], swapped[2]
    expect_value_error(
        lambda: mod.score_trials("swapped", swapped, 1.1, git_sha=GIT_SHA, hardware=DARWIN_HW),
        "swapped trial order",
    )

    zero_ms = make_trials(mod, pairs=6)
    zero_ms[4]["elapsed_ms"] = 0.0
    expect_value_error(
        lambda: mod.score_trials("zero_ms", zero_ms, 1.1, git_sha=GIT_SHA, hardware=DARWIN_HW),
        "zero elapsed_ms",
    )

    non_greedy = make_trials(mod, pairs=6)
    non_greedy[0]["trace"]["settings"]["temperature"] = 0.1
    expect_value_error(
        lambda: mod.score_trials("temp", non_greedy, 1.1, git_sha=GIT_SHA, hardware=DARWIN_HW),
        "non-greedy temperature",
    )

    diff_model = make_trials(mod, pairs=6)
    for row in diff_model:
        if row["slot"] == "B":
            row["trace"]["model"] = "models/other"
    expect_value_error(
        lambda: mod.score_trials("model", diff_model, 1.1, git_sha=GIT_SHA, hardware=DARWIN_HW),
        "mismatched model",
    )

    diff_prompt = make_trials(mod, pairs=6)
    for row in diff_prompt:
        if row["slot"] == "B":
            row["trace"]["prompt_token_ids"] = [1, 2, 3, 4, 5]
    expect_value_error(
        lambda: mod.score_trials("prompt", diff_prompt, 1.1, git_sha=GIT_SHA, hardware=DARWIN_HW),
        "mismatched prompt",
    )

    diff_settings = make_trials(mod, pairs=6)
    for row in diff_settings:
        if row["slot"] == "B":
            row["trace"]["settings"]["top_k"] = 4
    expect_value_error(
        lambda: mod.score_trials("settings", diff_settings, 1.1, git_sha=GIT_SHA, hardware=DARWIN_HW),
        "mismatched settings",
    )

    diff_stop = make_trials(mod, pairs=6)
    for row in diff_stop:
        row["trace"]["settings"]["max_new_tokens"] = 7
        if row["slot"] == "B":
            row["trace"]["stopped_by"] = "length"
    expect_value_error(
        lambda: mod.score_trials("stop", diff_stop, 1.1, git_sha=GIT_SHA, hardware=DARWIN_HW),
        "mismatched stopped_by",
    )

    diff_snap = make_trials(mod, pairs=6, snapshot_b=SNAP_B)
    expect_value_error(
        lambda: mod.score_trials("snap", diff_snap, 1.1, git_sha=GIT_SHA, hardware=DARWIN_HW),
        "mismatched snapshot_sha256",
    )

    nondet = make_trials(mod, pairs=6)
    nondet[5]["trace"]["generated_token_ids"] = [9, 8, 7, 6, 5, 4, 2]
    expect_value_error(
        lambda: mod.score_trials("nondet", nondet, 1.1, git_sha=GIT_SHA, hardware=DARWIN_HW),
        "non-deterministic A trace",
    )

    expect_value_error(
        lambda: mod.score_trials("bad_len", trials[:5], 1.1, git_sha=GIT_SHA, hardware=DARWIN_HW),
        "invalid trial count",
    )


def main() -> None:
    mod = load_module()
    tracemalloc.start()
    tracemalloc.reset_peak()
    verify_qualification_oracle(mod)
    verify_qualification_oracle(mod)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert isinstance(peak_bytes, int) and peak_bytes > 0
    print(json.dumps({"score": peak_bytes}))


if __name__ == "__main__":
    main()
