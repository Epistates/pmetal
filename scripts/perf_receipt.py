#!/usr/bin/env python3
"""Generate tamper-evident SHA-256 ABBA benchmark receipts (stdlib-only).

Interleaves baseline (A) and candidate (B) measurements in ``A, B, B, A`` order
to cancel thermal drift and background noise, computes median/IQR and speedup,
checks ``token_sha256`` parity, attaches git SHA + hardware metadata, and seals
the canonical JSON payload with a SHA-256 receipt digest.

Usage:
    python3 scripts/perf_receipt.py --self-test
    python3 scripts/perf_receipt.py --name pld_decode --baseline-ms 12.4,12.6 --candidate-ms 7.8,7.9 \\
        --baseline-sha abc123 --candidate-sha abc123 --out receipt.json
    python3 scripts/perf_receipt.py --name fwht --cmd-a "..." --cmd-b "..." --pairs 3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


RECEIPT_SCHEMA = "pmetal.perf_receipt.v1"


def canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    """Serialize a dict deterministically for SHA-256 digesting."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def compute_digest(payload_without_digest: dict[str, Any]) -> str:
    """Return lowercase hex SHA-256 over the canonical JSON representation."""
    return hashlib.sha256(canonical_json_bytes(payload_without_digest)).hexdigest()


def percentile(values: list[float], q: float) -> float:
    """Linearly interpolated percentile for ``q`` in ``[0.0, 1.0]``."""
    if not values:
        raise ValueError("percentile requires a non-empty list")
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    pos = q * (len(s) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(s[lo])
    frac = pos - lo
    return float(s[lo] * (1.0 - frac) + s[hi] * frac)


def summarize_samples(samples_ms: list[float]) -> dict[str, float]:
    """Compute count, min, max, median, q1, q3, and IQR for timing samples (ms)."""
    if not samples_ms:
        raise ValueError("samples_ms must not be empty")
    q1 = percentile(samples_ms, 0.25)
    med = percentile(samples_ms, 0.50)
    q3 = percentile(samples_ms, 0.75)
    return {
        "count": len(samples_ms),
        "min_ms": round(min(samples_ms), 6),
        "max_ms": round(max(samples_ms), 6),
        "median_ms": round(med, 6),
        "q1_ms": round(q1, 6),
        "q3_ms": round(q3, 6),
        "iqr_ms": round(q3 - q1, 6),
    }


def detect_git_sha() -> str:
    """Return current HEAD commit SHA or 'unknown' if git is unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return proc.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def detect_hardware_info() -> dict[str, str]:
    """Collect lightweight host platform and CPU metadata (stdlib only)."""
    info = {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_brand": platform.processor() or "unknown",
    }
    if sys.platform == "darwin":
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=True,
                timeout=3,
            )
            brand = proc.stdout.strip()
            if brand:
                info["cpu_brand"] = brand
        except (OSError, subprocess.SubprocessError):
            pass
    return info


def abba_schedule(pairs: int) -> list[str]:
    """Return interleaved ``A, B, B, A`` execution schedule for ``pairs`` blocks."""
    if pairs < 1:
        raise ValueError("pairs must be >= 1")
    order: list[str] = []
    for _ in range(pairs):
        order.extend(["A", "B", "B", "A"])
    return order


def run_timed_command(cmd: str) -> tuple[float, str]:
    """Execute shell command and return ``(elapsed_ms, stdout_sha256)``."""
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        shell=True,
        capture_output=True,
        check=True,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    out_sha = hashlib.sha256(proc.stdout).hexdigest()
    return elapsed_ms, out_sha


def build_receipt(
    name: str,
    baseline_ms: list[float],
    candidate_ms: list[float],
    schedule: list[str],
    baseline_token_sha256: str,
    candidate_token_sha256: str,
    min_speedup: float = 1.0,
    git_sha: str | None = None,
    hardware: dict[str, str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a signed ABBA performance receipt dictionary."""
    if any(t <= 0.0 for t in baseline_ms) or any(t <= 0.0 for t in candidate_ms):
        raise ValueError("all timing samples must be strictly positive")

    base_stats = summarize_samples(baseline_ms)
    cand_stats = summarize_samples(candidate_ms)
    speedup = base_stats["median_ms"] / cand_stats["median_ms"]
    parity_ok = (
        bool(baseline_token_sha256)
        and baseline_token_sha256 == candidate_token_sha256
    )
    passed = parity_ok and speedup >= min_speedup

    body: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "name": name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha if git_sha is not None else detect_git_sha(),
        "hardware": hardware if hardware is not None else detect_hardware_info(),
        "schedule": schedule,
        "baseline": {
            "samples_ms": [round(x, 6) for x in baseline_ms],
            "summary": base_stats,
            "token_sha256": baseline_token_sha256,
        },
        "candidate": {
            "samples_ms": [round(x, 6) for x in candidate_ms],
            "summary": cand_stats,
            "token_sha256": candidate_token_sha256,
        },
        "comparison": {
            "speedup_ratio": round(speedup, 6),
            "min_speedup_required": min_speedup,
            "token_sha256_parity": parity_ok,
            "passed": passed,
        },
    }
    if metadata:
        body["metadata"] = metadata

    digest = compute_digest(body)
    receipt = dict(body)
    receipt["receipt_sha256"] = digest
    return receipt


def verify_receipt(receipt: dict[str, Any]) -> bool:
    """Verify tamper-evident SHA-256 digest of a previously written receipt."""
    expected = receipt.get("receipt_sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        return False
    body = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    return compute_digest(body) == expected


def parse_float_list(raw: str) -> list[float]:
    return [float(part.strip()) for part in raw.split(",") if part.strip()]


def run_self_test() -> int:
    """Deterministic self-test covering ABBA order, stats, parity, and tamper detection."""
    sched = abba_schedule(2)
    assert sched == ["A", "B", "B", "A", "A", "B", "B", "A"], sched

    tok_sha = hashlib.sha256(b"token-stream-v1").hexdigest()
    receipt = build_receipt(
        name="self_test_abba",
        baseline_ms=[20.0, 20.4, 19.6, 20.2],
        candidate_ms=[10.0, 10.2, 9.8, 10.1],
        schedule=sched,
        baseline_token_sha256=tok_sha,
        candidate_token_sha256=tok_sha,
        min_speedup=1.5,
        git_sha="0000000000000000000000000000000000000000",
        hardware={"system": "TestOS", "machine": "arm64"},
    )
    assert receipt["comparison"]["token_sha256_parity"] is True
    assert receipt["comparison"]["passed"] is True
    assert 1.9 < receipt["comparison"]["speedup_ratio"] < 2.1
    assert verify_receipt(receipt) is True

    # Tamper detection: modifying speedup must invalidate digest.
    tampered = json.loads(json.dumps(receipt))
    tampered["comparison"]["speedup_ratio"] = 99.0
    assert verify_receipt(tampered) is False

    # Token parity failure must mark passed=False even when faster.
    bad_parity = build_receipt(
        name="self_test_parity_fail",
        baseline_ms=[20.0, 20.0],
        candidate_ms=[5.0, 5.0],
        schedule=["A", "B", "B", "A"],
        baseline_token_sha256="aaa",
        candidate_token_sha256="bbb",
        git_sha="0000000000000000000000000000000000000000",
        hardware={"system": "TestOS", "machine": "arm64"},
    )
    assert bad_parity["comparison"]["token_sha256_parity"] is False
    assert bad_parity["comparison"]["passed"] is False
    assert verify_receipt(bad_parity) is True

    # IQR check on known sequence [1, 2, 3, 4]
    stats = summarize_samples([1.0, 2.0, 3.0, 4.0])
    assert abs(stats["median_ms"] - 2.5) < 1e-9
    assert abs(stats["iqr_ms"] - 1.5) < 1e-9

    print("perf_receipt.py self-test OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate or verify SHA-256 ABBA benchmark receipts."
    )
    parser.add_argument("--self-test", action="store_true", help="Run built-in tests.")
    parser.add_argument("--verify", type=Path, help="Verify digest of an existing receipt JSON.")
    parser.add_argument("--name", default="benchmark", help="Benchmark name.")
    parser.add_argument("--pairs", type=int, default=2, help="Number of ABBA blocks.")
    parser.add_argument("--cmd-a", help="Baseline command to run for A slots.")
    parser.add_argument("--cmd-b", help="Candidate command to run for B slots.")
    parser.add_argument("--baseline-ms", help="Comma-separated baseline timings in ms.")
    parser.add_argument("--candidate-ms", help="Comma-separated candidate timings in ms.")
    parser.add_argument("--baseline-sha", default="", help="Baseline token_sha256.")
    parser.add_argument("--candidate-sha", default="", help="Candidate token_sha256.")
    parser.add_argument("--min-speedup", type=float, default=1.0, help="Required speedup ratio.")
    parser.add_argument("--out", type=Path, help="Write JSON receipt to this path.")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.verify is not None:
        data = json.loads(args.verify.read_text(encoding="utf-8"))
        ok = verify_receipt(data)
        print("VALID" if ok else "INVALID")
        return 0 if ok else 1

    if args.cmd_a and args.cmd_b:
        schedule = abba_schedule(args.pairs)
        a_ms: list[float] = []
        b_ms: list[float] = []
        a_hashes: set[str] = set()
        b_hashes: set[str] = set()
        for slot in schedule:
            cmd = args.cmd_a if slot == "A" else args.cmd_b
            ms, out_sha = run_timed_command(cmd)
            if slot == "A":
                a_ms.append(ms)
                a_hashes.add(out_sha)
            else:
                b_ms.append(ms)
                b_hashes.add(out_sha)
        if len(a_hashes) != 1 or len(b_hashes) != 1:
            print("WARNING: non-deterministic output across repeated runs", file=sys.stderr)
        base_sha = next(iter(a_hashes))
        cand_sha = next(iter(b_hashes))
    elif args.baseline_ms and args.candidate_ms:
        a_ms = parse_float_list(args.baseline_ms)
        b_ms = parse_float_list(args.candidate_ms)
        schedule = abba_schedule(max(1, min(len(a_ms), len(b_ms)) // 2))
        base_sha = args.baseline_sha
        cand_sha = args.candidate_sha
    else:
        parser.error("provide either --self-test, --verify, --cmd-a/--cmd-b, or --baseline-ms/--candidate-ms")
        return 2

    receipt = build_receipt(
        name=args.name,
        baseline_ms=a_ms,
        candidate_ms=b_ms,
        schedule=schedule,
        baseline_token_sha256=base_sha,
        candidate_token_sha256=cand_sha,
        min_speedup=args.min_speedup,
    )
    rendered = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0 if receipt["comparison"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
