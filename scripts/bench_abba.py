#!/usr/bin/env python3
"""Reproducible, apples-to-apples ABBA external benchmark harness (stdlib-only).

Runs interleaved ABBA trials comparing a baseline command (``A``) against a
candidate command (``B``, defaulting to ``pmetal``) for either greedy inference
or streamed training workloads.

Separates every phase cleanly per trial:
  - ``cold_boot_ms``            (process start + weight load)
  - ``ttft_ms`` & ``prefill_tok_s``
  - ``sustained_decode_tok_s``
  - ``process_cpu_ms`` & ``thread_cpu_ms`` (``RUSAGE_CHILDREN``)
  - ``phys_footprint_bytes``    (exact Mach ``task_vm_info.phys_footprint``)
  - ``swap_delta_bytes``        (exact ``vm.swapusage`` delta)
  - ``token_sha256``            (greedy parity digest)

Seals all interleaved ABBA results into a tamper-evident SHA-256 JSON receipt
(``pmetal.abba_bench.v1``), supporting ``--require-quiet``, ``--resume``,
``--verify``, ``--markdown``, and ``--self-test``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import resource
import shlex
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import perf_receipt as perf


ABBA_SCHEMA = "pmetal.abba_bench.v1"
ABBA_PARTIAL_SCHEMA = "pmetal.abba_partial.v1"
DEFAULT_PROMPT = (
    "Write a Python function that merges two sorted lists and explain its time complexity."
)

_STEP_TIME_RE = re.compile(r"([0-9.]+)\s*s/(?:step|update)")


def canonical_token_sha256(token_ids: list[int] | None, text: str) -> tuple[str, str]:
    """Return ``(token_sha256, parity_kind)`` using exact token IDs when available, else UTF-8 text."""
    if token_ids is not None and len(token_ids) > 0:
        return perf.compute_digest({"ids": token_ids}), "token_ids"
    normalized = text.strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest(), "utf8_text"


def build_pmetal_command(
    *,
    binary: str,
    model: str,
    prompt: str,
    max_tokens: int,
    seed: int = 42,
    dataset: str | None = None,
    steps: int = 4,
    seq_len: int = 128,
    extra_args: list[str] | None = None,
) -> list[str]:
    """Construct a reproducible greedy inference or streamed training command for ``pmetal``."""
    extra = list(extra_args or [])
    if dataset is not None:
        return [
            binary,
            "train",
            "--model",
            model,
            "--dataset",
            dataset,
            "--stream-layers",
            "--batch-size",
            "1",
            "--gradient-accumulation-steps",
            "1",
            "--max-seq-len",
            str(seq_len),
            "--max-steps",
            str(steps),
            "--seed",
            str(seed),
            *extra,
        ]
    return [
        binary,
        "infer",
        "--model",
        model,
        "--prompt",
        prompt,
        "--max-tokens",
        str(max_tokens),
        "--temperature",
        "0",
        "--seed",
        str(seed),
        "--json",
        *extra,
    ]


def parse_trial_output(
    mode: str,
    stdout_text: str,
    stderr_text: str,
    wall_ms: float,
) -> dict[str, Any]:
    """Normalize structured JSON or step-timing stdout/stderr into canonical metrics."""
    stripped = stdout_text.strip()
    if stripped.startswith("{"):
        obj = json.loads(stripped)
        if mode == "training" or "s_per_step" in obj or isinstance(obj.get("metrics"), dict):
            metrics = obj.get("metrics", obj)
            s_per_step = float(metrics.get("s_per_step", wall_ms / 1000.0))
            step_ms = s_per_step * 1000.0
            return {
                "cold_boot_ms": 0.0,
                "ttft_ms": round(step_ms, 3),
                "prefill_tok_s": 0.0,
                "sustained_decode_tok_s": round(1000.0 / max(step_ms, 1e-6), 4),
                "step_ms": round(step_ms, 3),
                "token_sha256": hashlib.sha256(b"train").hexdigest(),
                "parity_kind": "training_step",
            }
        load_ms = float(
            obj.get(
                "cold_boot_ms",
                float(obj.get("model_load_seconds", obj.get("load_s", 0.0))) * 1000.0,
            )
        )
        ttft_ms = float(
            obj.get(
                "ttft_ms",
                float(obj.get("time_to_first_token_seconds", 0.0)) * 1000.0,
            )
        )
        gen_s = float(obj.get("seconds", 0.0))
        prompt_toks = int(obj.get("prompt_tokens", 0))
        gen_toks = int(obj.get("generated_tokens", 0))
        decode_s = max(gen_s - (ttft_ms / 1000.0), 1e-6)
        prefill_tps = float(obj.get("prefill_tok_s", obj.get("prompt_tps", 0.0))) or (
            (prompt_toks / (ttft_ms / 1000.0)) if ttft_ms > 0 and prompt_toks > 0 else 0.0
        )
        decode_tps = float(
            obj.get(
                "decode_tokens_per_second",
                obj.get(
                    "sustained_decode_tok_s",
                    obj.get("decode_tok_s", obj.get("generation_tps", 0.0)),
                ),
            )
        ) or (max(gen_toks - 1, 0) / decode_s if gen_toks > 1 else 0.0)
        ids = obj.get("generated_token_ids", obj.get("token_ids"))
        text = str(obj.get("text", obj.get("output", "")))
        tok_sha, parity_kind = canonical_token_sha256(ids if isinstance(ids, list) else None, text)
        return {
            "cold_boot_ms": round(load_ms, 3),
            "ttft_ms": round(ttft_ms, 3),
            "prefill_tok_s": round(prefill_tps, 3),
            "sustained_decode_tok_s": round(decode_tps, 3),
            "prompt_tokens": prompt_toks,
            "generated_tokens": gen_toks,
            "token_sha256": tok_sha,
            "parity_kind": parity_kind,
        }

    if mode == "training":
        step_m = _STEP_TIME_RE.search(stdout_text + "\n" + stderr_text)
        step_ms = float(step_m.group(1)) * 1000.0 if step_m else wall_ms
        return {
            "cold_boot_ms": 0.0,
            "ttft_ms": round(step_ms, 3),
            "prefill_tok_s": 0.0,
            "sustained_decode_tok_s": round(1000.0 / max(step_ms, 1e-6), 4),
            "step_ms": round(step_ms, 3),
            "token_sha256": hashlib.sha256(b"train").hexdigest(),
            "parity_kind": "training_step",
        }

    tok_sha, parity_kind = canonical_token_sha256(None, stripped)
    return {
        "cold_boot_ms": 0.0,
        "ttft_ms": 0.0,
        "prefill_tok_s": 0.0,
        "sustained_decode_tok_s": 0.0,
        "prompt_tokens": 0,
        "generated_tokens": 0,
        "token_sha256": tok_sha,
        "parity_kind": parity_kind,
    }


def execute_trial(
    label: str,
    argv: list[str],
    *,
    mode: str = "inference",
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    """Run one trial measuring wall time, CPU time, Mach phys_footprint, and swap delta."""
    use_macos_time = sys.platform == "darwin" and os.access("/usr/bin/time", os.X_OK)
    exec_argv = ["/usr/bin/time", "-l", *argv] if use_macos_time else argv

    ru_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    thread_before = perf._thread_cpu_ns()
    swap_before = perf.read_swap_used_bytes()
    t0 = time.perf_counter_ns()
    proc = subprocess.run(
        exec_argv,
        shell=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout_s,
        check=True,
        env=perf.scrub_child_env(),
    )
    wall_ms = (time.perf_counter_ns() - t0) / 1e6
    thread_after = perf._thread_cpu_ns()
    ru_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    swap_after = perf.read_swap_used_bytes()

    stdout_text = proc.stdout.decode("utf-8", errors="replace")
    stderr_text = proc.stderr.decode("utf-8", errors="replace")
    parsed = parse_trial_output(mode, stdout_text, stderr_text, wall_ms)
    process_cpu_ms = max(
        0.0,
        ((ru_after.ru_utime - ru_before.ru_utime) + (ru_after.ru_stime - ru_before.ru_stime))
        * 1000.0,
    )
    thread_cpu_ms = max(0.0, (thread_after - thread_before) / 1e6)
    swap_delta_bytes = (
        max(0, swap_after - swap_before)
        if swap_before is not None and swap_after is not None
        else 0
    )
    phys_footprint_bytes = (
        perf.parse_peak_footprint_bytes(stderr_text) if use_macos_time else None
    )
    return {
        "label": label,
        "wall_ms": round(wall_ms, 6),
        "process_cpu_ms": round(process_cpu_ms, 6),
        "thread_cpu_ms": round(thread_cpu_ms, 6),
        "phys_footprint_bytes": phys_footprint_bytes,
        "swap_delta_bytes": swap_delta_bytes,
        **parsed,
    }


def summarize_trials(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate measured ABBA trials (excluding warmup) for one side."""
    if not rows:
        raise ValueError("cannot summarize empty trial list")
    med = lambda key: round(perf.percentile([float(r[key]) for r in rows], 0.5), 4)
    phys = [r["phys_footprint_bytes"] for r in rows if type(r.get("phys_footprint_bytes")) is int]
    swaps = [int(r.get("swap_delta_bytes", 0)) for r in rows]
    hashes = {r["token_sha256"] for r in rows}
    deterministic = len(hashes) == 1
    return {
        "trials": len(rows),
        "median_wall_ms": med("wall_ms"),
        "median_cold_boot_ms": med("cold_boot_ms"),
        "median_ttft_ms": med("ttft_ms"),
        "median_prefill_tok_s": med("prefill_tok_s"),
        "median_sustained_decode_tok_s": med("sustained_decode_tok_s"),
        "median_process_cpu_ms": med("process_cpu_ms"),
        "median_thread_cpu_ms": med("thread_cpu_ms"),
        "peak_phys_footprint_bytes": max(phys) if phys else None,
        "max_swap_delta_bytes": max(swaps) if swaps else 0,
        "token_sha256": rows[0]["token_sha256"],
        "parity_kind": rows[0].get("parity_kind", "utf8_text"),
        "deterministic": deterministic,
    }


def run_abba_pair(
    baseline_label: str,
    baseline_argv: list[str],
    candidate_label: str,
    candidate_argv: list[str],
    *,
    mode: str = "inference",
    pairs: int = 3,
    require_quiet: bool = False,
    quiet_timeout_s: float = 60.0,
    timeout_s: float = 600.0,
    checkpoint_path: Path | None = None,
    resume: bool = False,
    fingerprint: dict[str, Any] | None = None,
    runner=execute_trial,
) -> dict[str, Any]:
    """Run an interleaved ABBA head-to-head comparison between baseline A and candidate B."""
    schedule = perf.abba_schedule(pairs)
    full_slots = ["A", "B", *schedule]
    spec = {
        "A": (baseline_label, baseline_argv),
        "B": (candidate_label, candidate_argv),
    }

    trials: list[dict[str, Any]] = []
    if resume and checkpoint_path is not None and checkpoint_path.is_file():
        data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if data.get("schema") != ABBA_PARTIAL_SCHEMA:
            raise ValueError(f"invalid partial checkpoint schema in {checkpoint_path}")
        if fingerprint is not None and data.get("fingerprint") != fingerprint:
            raise ValueError(f"resume fingerprint mismatch in {checkpoint_path}")
        trials = list(data.get("trials", []))

    for idx in range(len(trials), len(full_slots)):
        slot = full_slots[idx]
        label, argv = spec[slot]
        host_ctx: dict[str, Any] = {}
        if require_quiet:
            host_ctx = perf._wait_for_host_sample(
                require_quiet=True, quiet_timeout_s=quiet_timeout_s
            )
        measured = runner(label, argv, mode=mode, timeout_s=timeout_s)
        trials.append({"slot": slot, **host_ctx, **measured})
        if checkpoint_path is not None:
            done = len(trials)
            if done == 2 or (done > 2 and (done - 2) % 4 == 0):
                tmp = Path(f"{checkpoint_path}.tmp")
                tmp.write_text(
                    json.dumps(
                        {
                            "schema": ABBA_PARTIAL_SCHEMA,
                            "fingerprint": fingerprint,
                            "completed_rounds": max(0, (done - 2) // 4),
                            "trials": trials,
                        },
                        indent=2,
                        sort_keys=True,
                        allow_nan=False,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                tmp.replace(checkpoint_path)

    rows_a = [r for r in trials[2:] if r["slot"] == "A"]
    rows_b = [r for r in trials[2:] if r["slot"] == "B"]
    sum_a = summarize_trials(rows_a)
    sum_b = summarize_trials(rows_b)

    decode_speedup = (
        round(sum_b["median_sustained_decode_tok_s"] / sum_a["median_sustained_decode_tok_s"], 4)
        if sum_a["median_sustained_decode_tok_s"] > 0 and sum_b["median_sustained_decode_tok_s"] > 0
        else None
    )
    prefill_speedup = (
        round(sum_b["median_prefill_tok_s"] / sum_a["median_prefill_tok_s"], 4)
        if sum_a["median_prefill_tok_s"] > 0 and sum_b["median_prefill_tok_s"] > 0
        else None
    )
    wall_speedup = (
        round(sum_a["median_wall_ms"] / sum_b["median_wall_ms"], 4)
        if sum_a["median_wall_ms"] > 0 and sum_b["median_wall_ms"] > 0
        else None
    )
    token_parity = bool(
        sum_a["token_sha256"]
        and sum_a["token_sha256"] == sum_b["token_sha256"]
        and sum_a["deterministic"]
        and sum_b["deterministic"]
    )
    return {
        "baseline_label": baseline_label,
        "candidate_label": candidate_label,
        "schedule": schedule,
        "baseline": sum_a,
        "candidate": sum_b,
        "comparison": {
            "wall_speedup_b_over_a": wall_speedup,
            "decode_speedup_b_over_a": decode_speedup,
            "prefill_speedup_b_over_a": prefill_speedup,
            "token_sha256_parity": token_parity,
            "zero_swap_candidate": sum_b["max_swap_delta_bytes"] == 0,
        },
        "trials": trials,
    }


def build_abba_receipt(
    name: str,
    model: str,
    mode: str,
    comparisons: list[dict[str, Any]],
    *,
    hardware: dict[str, Any] | None = None,
    git_sha: str | None = None,
    require_quiet: bool = False,
) -> dict[str, Any]:
    """Seal ABBA benchmark results with a canonical SHA-256 ``receipt_sha256``."""
    body: dict[str, Any] = {
        "schema": ABBA_SCHEMA,
        "name": name,
        "mode": mode,
        "model": model,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha if git_sha is not None else perf.detect_git_sha(),
        "hardware": hardware if hardware is not None else perf.detect_hardware_info(),
        "require_quiet": require_quiet,
        "comparisons": comparisons,
    }
    body["receipt_sha256"] = perf.compute_digest(body)
    return body


def render_markdown_table(receipt: dict[str, Any]) -> str:
    """Format a sealed ABBA receipt as a clean Markdown benchmark table."""
    lines = [
        f"### {receipt['name']} ({receipt['model']}, mode={receipt['mode']})",
        "",
        "| Pair (A vs B) | Boot A/B (ms) | TTFT A/B (ms) | Prefill A/B (tok/s) | Decode A/B (tok/s) | Decode Speedup | Peak Phys A/B (GiB) | Swap Δ B | Parity |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    gib = lambda b: f"{b / (1 << 30):.2f}" if isinstance(b, int) else "—"
    for c in receipt["comparisons"]:
        a, b, cmp_ = c["baseline"], c["candidate"], c["comparison"]
        sp = f"{cmp_['decode_speedup_b_over_a']:.2f}×" if cmp_.get("decode_speedup_b_over_a") else "—"
        parity = "PASS" if cmp_["token_sha256_parity"] else "DIFF"
        lines.append(
            f"| `{c['baseline_label']}` vs **`{c['candidate_label']}`** "
            f"| {a['median_cold_boot_ms']:.1f} / {b['median_cold_boot_ms']:.1f} "
            f"| {a['median_ttft_ms']:.1f} / {b['median_ttft_ms']:.1f} "
            f"| {a['median_prefill_tok_s']:.1f} / {b['median_prefill_tok_s']:.1f} "
            f"| {a['median_sustained_decode_tok_s']:.1f} / **{b['median_sustained_decode_tok_s']:.1f}** "
            f"| **{sp}** "
            f"| {gib(a['peak_phys_footprint_bytes'])} / {gib(b['peak_phys_footprint_bytes'])} "
            f"| {b['max_swap_delta_bytes']} B "
            f"| {parity} |"
        )
    return "\n".join(lines) + "\n"


def run_self_test() -> int:
    """Offline self-test covering command construction, parsing, ABBA stats, resume, and tamper sealing."""
    infer_cmd = build_pmetal_command(
        binary="/usr/local/bin/pmetal",
        model="/models/qwen3-4b",
        prompt="hello",
        max_tokens=32,
    )
    assert infer_cmd[:2] == ["/usr/local/bin/pmetal", "infer"]
    train_cmd = build_pmetal_command(
        binary="/usr/local/bin/pmetal",
        model="/models/qwen3-4b",
        prompt="",
        max_tokens=0,
        dataset="/tmp/chats.jsonl",
    )
    assert train_cmd[:2] == ["/usr/local/bin/pmetal", "train"]

    p_infer = parse_trial_output(
        "inference",
        json.dumps(
            {
                "model_load_seconds": 0.22,
                "time_to_first_token_seconds": 0.04,
                "seconds": 0.44,
                "prompt_tokens": 128,
                "generated_tokens": 65,
                "decode_tokens_per_second": 160.0,
                "generated_token_ids": [1, 2, 3],
                "text": "ok",
            }
        ),
        "",
        700.0,
    )
    assert p_infer["cold_boot_ms"] == 220.0
    assert p_infer["sustained_decode_tok_s"] == 160.0
    assert p_infer["parity_kind"] == "token_ids"

    p_train = parse_trial_output(
        "training", json.dumps({"metrics": {"s_per_step": 18.5}}), "", 18500.0
    )
    assert p_train["step_ms"] == 18500.0

    same_sha = hashlib.sha256(b"identical-greedy-output").hexdigest()

    def fake_runner(
        label: str,
        _argv: list[str],
        *,
        mode: str = "inference",
        timeout_s: float = 600.0,
    ) -> dict[str, Any]:
        del mode, timeout_s
        fast = label == "candidate"
        return {
            "label": label,
            "wall_ms": 400.0 if fast else 900.0,
            "process_cpu_ms": 20.0 if fast else 140.0,
            "thread_cpu_ms": 1.0,
            "phys_footprint_bytes": 4 * (1 << 30) if fast else 6 * (1 << 30),
            "swap_delta_bytes": 0,
            "cold_boot_ms": 210.0 if fast else 2400.0,
            "ttft_ms": 35.0 if fast else 95.0,
            "prefill_tok_s": 3600.0 if fast else 1350.0,
            "sustained_decode_tok_s": 240.0 if fast else 110.0,
            "token_sha256": same_sha,
            "parity_kind": "utf8_text",
        }

    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "bench.json.partial.json"
        fp = {"model": "qwen3-4b", "pairs": 2}
        pair = run_abba_pair(
            "baseline",
            ["baseline-bin"],
            "candidate",
            ["pmetal"],
            pairs=2,
            checkpoint_path=ckpt,
            fingerprint=fp,
            runner=fake_runner,
        )
        assert pair["comparison"]["token_sha256_parity"] is True
        assert pair["comparison"]["decode_speedup_b_over_a"] > 2.0
        assert ckpt.is_file()

        resumed = run_abba_pair(
            "baseline",
            ["baseline-bin"],
            "candidate",
            ["pmetal"],
            pairs=2,
            checkpoint_path=ckpt,
            resume=True,
            fingerprint=fp,
            runner=fake_runner,
        )
        assert resumed["comparison"] == pair["comparison"]
        try:
            run_abba_pair(
                "baseline",
                ["baseline-bin"],
                "candidate",
                ["pmetal"],
                pairs=2,
                checkpoint_path=ckpt,
                resume=True,
                fingerprint={"model": "different", "pairs": 2},
                runner=fake_runner,
            )
            raise AssertionError("expected resume mismatch error")
        except ValueError:
            pass

        receipt = build_abba_receipt(
            "self_test_abba",
            "Qwen/Qwen3-4B",
            "inference",
            [pair],
            git_sha="0" * 40,
            hardware={"system": "Darwin", "machine": "arm64"},
        )
        assert perf.verify_receipt(receipt) is True
        tampered = json.loads(json.dumps(receipt))
        tampered["comparisons"][0]["candidate"]["median_sustained_decode_tok_s"] = 9999.0
        assert perf.verify_receipt(tampered) is False
        md = render_markdown_table(receipt)
        assert "baseline" in md and "candidate" in md and "PASS" in md

    print("bench_abba.py self-test OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run built-in verification tests.")
    parser.add_argument("--verify", type=Path, help="Verify SHA-256 integrity of an ABBA receipt.")
    parser.add_argument("--name", default="pmetal_abba", help="Benchmark suite name.")
    parser.add_argument("--mode", choices=("inference", "training"), default="inference")
    parser.add_argument("--model", help="Model path or ID for pmetal.")
    parser.add_argument("--dataset", help="Dataset JSONL path for training mode.")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Greedy inference prompt.")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--steps", type=int, default=6, help="Training steps for training mode.")
    parser.add_argument("--seq-len", type=int, default=128, help="Training sequence length.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pairs", type=int, default=3, help="Number of ABBA rounds.")
    parser.add_argument("--baseline-label", default="baseline", help="Label for baseline A.")
    parser.add_argument(
        "--baseline-cmd",
        help="Shell-tokenized baseline command line A (required unless --self-test or --verify).",
    )
    parser.add_argument("--candidate-label", default="pmetal", help="Label for candidate B.")
    parser.add_argument(
        "--candidate-cmd",
        help="Optional custom command line B; defaults to invoking --pmetal-bin.",
    )
    parser.add_argument("--pmetal-bin", default="target/release/pmetal")
    parser.add_argument("--require-quiet", action="store_true")
    parser.add_argument("--quiet-timeout", type=float, default=60.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--markdown", action="store_true", help="Print Markdown summary to stderr.")
    parser.add_argument("--out", type=Path, help="Output path for sealed JSON receipt.")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.verify:
        data = json.loads(args.verify.read_text(encoding="utf-8"))
        ok = isinstance(data, dict) and data.get("schema") == ABBA_SCHEMA and perf.verify_receipt(data)
        print("VALID" if ok else "INVALID")
        return 0 if ok else 1

    if not args.baseline_cmd:
        parser.error("--baseline-cmd is required unless using --self-test or --verify")

    baseline_argv = shlex.split(args.baseline_cmd)
    if args.candidate_cmd:
        candidate_argv = shlex.split(args.candidate_cmd)
    else:
        if not args.model:
            parser.error("--model is required when --candidate-cmd is omitted")
        candidate_argv = build_pmetal_command(
            binary=args.pmetal_bin,
            model=args.model,
            prompt=args.prompt,
            max_tokens=args.max_tokens,
            seed=args.seed,
            dataset=args.dataset if args.mode == "training" else None,
            steps=args.steps,
            seq_len=args.seq_len,
        )

    hw = perf.detect_hardware_info()
    ckpt = Path(f"{args.out}.partial.json") if args.out is not None else None
    fp = {
        "hardware": hw,
        "baseline_label": args.baseline_label,
        "baseline_build": perf.detect_build_metadata(shlex.join(baseline_argv)),
        "candidate_label": args.candidate_label,
        "candidate_build": perf.detect_build_metadata(shlex.join(candidate_argv)),
        "model": args.model or "custom",
        "pairs": args.pairs,
        "require_quiet": args.require_quiet,
    }
    pair = run_abba_pair(
        args.baseline_label,
        baseline_argv,
        args.candidate_label,
        candidate_argv,
        mode=args.mode,
        pairs=args.pairs,
        require_quiet=args.require_quiet,
        quiet_timeout_s=args.quiet_timeout,
        timeout_s=args.timeout,
        checkpoint_path=ckpt,
        resume=args.resume,
        fingerprint=fp,
    )
    if ckpt is not None and ckpt.is_file():
        ckpt.unlink()

    receipt = build_abba_receipt(
        args.name,
        args.model or "custom",
        args.mode,
        [pair],
        hardware=hw,
        require_quiet=args.require_quiet,
    )
    rendered = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    if args.markdown:
        sys.stderr.write(render_markdown_table(receipt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
