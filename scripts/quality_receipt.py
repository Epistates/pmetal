#!/usr/bin/env python3
"""Generate tamper-evident SHA-256 quality receipts (stdlib-only).

Evaluates core quantization / kernel / speculative-decoding quality gates:
- KL divergence (``D_KL(P || Q)``) against FP32/reference probabilities or logits
- Top-1 argmax agreement rate
- Tool-call logit margin (minimum margin on expected tool-call token)
- Long-context needle recall rate

Seals the canonical JSON payload with a SHA-256 ``receipt_sha256`` digest and
supports ``--verify`` and ``--self-test``.

Usage:
    python3 scripts/quality_receipt.py --self-test
    python3 scripts/quality_receipt.py --name q4_eval --kl 0.008 --top1 0.992 \\
        --tool-margin 2.4 --needle-recall 1.0 --out quality.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


RECEIPT_SCHEMA = "pmetal.quality_receipt.v1"


def canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    """Serialize a dict deterministically for SHA-256 digesting."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def compute_digest(payload_without_digest: dict[str, Any]) -> str:
    """Return lowercase hex SHA-256 over the canonical JSON representation."""
    return hashlib.sha256(canonical_json_bytes(payload_without_digest)).hexdigest()


def softmax(logits: list[float]) -> list[float]:
    """Numerically stable softmax over a 1D float vector."""
    if not logits:
        raise ValueError("logits must not be empty")
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    denom = sum(exps)
    return [e / denom for e in exps]


def kl_divergence_from_probs(p: list[float], q: list[float], eps: float = 1e-12) -> float:
    """Compute forward KL divergence ``sum(p_i * log(p_i / q_i))``."""
    if len(p) != len(q) or not p:
        raise ValueError("p and q must be non-empty and equal length")
    total = 0.0
    for pi, qi in zip(p, q):
        if pi < 0.0 or qi < 0.0:
            raise ValueError("probabilities must be non-negative")
        if pi > 0.0:
            total += pi * math.log(pi / max(qi, eps))
    return total


def kl_and_top1_from_logits(
    ref_rows: list[list[float]], cand_rows: list[list[float]]
) -> tuple[float, float]:
    """Compute mean KL divergence and top-1 agreement across logit rows."""
    if len(ref_rows) != len(cand_rows) or not ref_rows:
        raise ValueError("ref_rows and cand_rows must be non-empty and equal length")
    kl_sum = 0.0
    agree = 0
    for ref, cand in zip(ref_rows, cand_rows):
        if (len(ref) < 2 or len(ref) != len(cand)
                or any(type(x) not in (float, int) or not math.isfinite(x)
                       for row in (ref, cand) for x in row)):
            raise ValueError("expected aligned finite full-vocabulary logits")
        # Work in log space so underflow in q cannot hide a large error.
        def log_probs(row):
            peak = max(row)
            z = math.log(math.fsum(math.exp(x - peak) for x in row))
            return [x - peak - z for x in row]

        lp, lq = log_probs(ref), log_probs(cand)
        distance = math.fsum(math.exp(a) * (a - b) for a, b in zip(lp, lq))
        if not math.isfinite(distance):
            raise ValueError("non-finite KL divergence")
        kl_sum += max(0.0, distance)
        ref_top = max(range(len(ref)), key=ref.__getitem__)
        cand_top = max(range(len(cand)), key=cand.__getitem__)
        if ref_top == cand_top:
            agree += 1
    n = len(ref_rows)
    return kl_sum / n, agree / n


def build_quality_receipt(
    name: str,
    kl_divergence: float,
    top1_agreement: float,
    tool_call_logit_margin: float,
    needle_recall: float,
    max_kl: float = 0.05,
    min_top1: float = 0.95,
    min_tool_margin: float = 0.5,
    min_needle_recall: float = 0.95,
    model_id: str = "",
    quant_mode: str = "",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a quality receipt dictionary with pass/fail gates."""
    values = [
        kl_divergence,
        top1_agreement,
        tool_call_logit_margin,
        needle_recall,
    ]
    if not all(math.isfinite(v) for v in [*values, max_kl, min_top1, min_tool_margin, min_needle_recall]):
        raise ValueError("quality metrics must all be finite")

    if min(kl_divergence, max_kl) < 0 or not all(
        0 <= v <= 1 for v in (needle_recall, top1_agreement, min_top1, min_needle_recall)
    ):
        raise ValueError("negative KL or agreement/recall outside [0,1]")

    checks = {
        "kl_divergence_ok": kl_divergence <= max_kl,
        "top1_agreement_ok": top1_agreement >= min_top1,
        "tool_call_logit_margin_ok": tool_call_logit_margin >= min_tool_margin,
        "needle_recall_ok": needle_recall >= min_needle_recall,
    }
    passed = all(checks.values())

    body: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "source": "imported_metrics",
        "name": name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "quant_mode": quant_mode,
        "metrics": {
            "kl_divergence": round(kl_divergence, 8),
            "top1_agreement": round(top1_agreement, 6),
            "tool_call_logit_margin": round(tool_call_logit_margin, 6),
            "needle_recall": round(needle_recall, 6),
        },
        "thresholds": {
            "max_kl_divergence": max_kl,
            "min_top1_agreement": min_top1,
            "min_tool_call_logit_margin": min_tool_margin,
            "min_needle_recall": min_needle_recall,
        },
        "checks": checks,
        "passed": passed,
    }
    if metadata:
        body["metadata"] = metadata

    digest = compute_digest(body)
    receipt = dict(body)
    receipt["receipt_sha256"] = digest
    return receipt


def score_evidence(path, name, model_id, quant_mode, **thresholds):
    """Read one aligned full-logit pair or exact retrieval result per JSONL line."""
    if not model_id.strip() or not quant_mode.strip():
        raise ValueError("evidence requires model ID and quantization mode")
    digest = hashlib.sha256()
    positions = needles = hits = tools = 0
    kl = agreement = 0.0
    margin = math.inf
    vocab = None
    seen = set()
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            item = json.loads(line)
            key = item["id"]
            if not isinstance(key, str) or not key.strip() or key in seen:
                raise ValueError("every evidence row requires a unique nonempty ID")
            seen.add(key)
            if item["kind"] == "needle":
                expected, actual = item["expected"], item["actual"]
                if not isinstance(expected, str) or not expected.strip() or not isinstance(actual, str):
                    raise ValueError("invalid retrieval strings")
                hits += actual == expected
                needles += 1
            elif item["kind"] == "logits":
                ref, cand = item["reference"], item["candidate"]
                if not isinstance(ref, list) or not isinstance(cand, list):
                    raise ValueError("logits must be arrays")
                if vocab is None:
                    vocab = len(ref)
                if len(ref) != vocab:
                    raise ValueError("vocabulary changed")
                divergence, same = kl_and_top1_from_logits([ref], [cand])
                positions += 1
                kl += divergence
                agreement += same
                if "tool_token" in item:
                    target = item["tool_token"]
                    if type(target) is not int or not 0 <= target < vocab:
                        raise ValueError("invalid tool token ID")
                    tools += 1
                    margin = min(margin, cand[target] - max(
                        value for i, value in enumerate(cand) if i != target))
            else:
                raise ValueError("unknown evidence row kind")
    if not (positions and needles and tools):
        raise ValueError("need logits, tool targets and retrieval cases")
    receipt = build_quality_receipt(
        name, kl / positions, agreement / positions, margin, hits / needles,
        model_id=model_id, quant_mode=quant_mode, **thresholds,
    )
    del receipt["receipt_sha256"]
    receipt.update(source="paired_logits_v1", evidence_sha256=digest.hexdigest(),
                   counts=dict(positions=positions, needles=needles, tools=tools, vocab=vocab))
    receipt["receipt_sha256"] = compute_digest(receipt)
    return receipt


def qualifies(receipt, path):
    """Replay published evidence using the standard thresholds."""
    if not verify_receipt(receipt) or receipt.get("source") != "paired_logits_v1":
        return False
    replay = score_evidence(path, receipt["name"], receipt["model_id"], receipt["quant_mode"])
    return replay["passed"] and all(
        receipt.get(k) == v for k, v in replay.items()
        if k not in ("created_at_utc", "receipt_sha256")
    )


def verify_receipt(receipt: dict[str, Any]) -> bool:
    """Verify tamper-evident SHA-256 digest of a quality receipt."""
    expected = receipt.get("receipt_sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        return False
    body = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    return compute_digest(body) == expected


def run_self_test() -> int:
    """Deterministic self-test covering KL/top-1 math, thresholds, and digest sealing."""
    ref = [[4.0, 1.0, 0.2], [0.1, 3.5, 0.4]]
    cand_close = [[3.95, 1.02, 0.21], [0.12, 3.45, 0.39]]
    kl_close, top1_close = kl_and_top1_from_logits(ref, cand_close)
    assert 0.0 <= kl_close < 0.01, kl_close
    assert top1_close == 1.0

    # Identical logits give KL == 0 and top1 == 1.0
    kl_zero, top1_zero = kl_and_top1_from_logits(ref, ref)
    assert abs(kl_zero) < 1e-12
    assert top1_zero == 1.0

    good = build_quality_receipt(
        name="self_test_pass",
        kl_divergence=kl_close,
        top1_agreement=top1_close,
        tool_call_logit_margin=2.2,
        needle_recall=1.0,
        model_id="tiny-test",
        quant_mode="fp16",
    )
    assert good["passed"] is True
    assert all(good["checks"].values())
    assert verify_receipt(good) is True

    # Tamper detection
    tampered = json.loads(json.dumps(good))
    tampered["metrics"]["needle_recall"] = 0.1
    assert verify_receipt(tampered) is False

    # Threshold failure detection
    bad = build_quality_receipt(
        name="self_test_fail",
        kl_divergence=0.25,
        top1_agreement=0.80,
        tool_call_logit_margin=0.1,
        needle_recall=0.50,
    )
    assert bad["passed"] is False
    assert not any(bad["checks"].values())
    assert verify_receipt(bad) is True

    print("quality_receipt.py self-test OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate or verify SHA-256 quality receipts."
    )
    parser.add_argument("--self-test", action="store_true", help="Run built-in tests.")
    parser.add_argument("--verify", type=Path, help="Verify digest of an existing receipt JSON.")
    parser.add_argument("--evidence", type=Path, help="Paired logits and retrieval JSONL")
    parser.add_argument("--qualify", type=Path, help="Replay sealed receipt against --evidence")
    parser.add_argument("--name", default="quality_eval", help="Evaluation name.")
    parser.add_argument("--model-id", default="", help="Model identifier.")
    parser.add_argument("--quant-mode", default="", help="Quantization mode.")
    parser.add_argument("--kl", type=float, help="Mean KL divergence.")
    parser.add_argument("--top1", type=float, help="Top-1 agreement fraction [0, 1].")
    parser.add_argument("--tool-margin", type=float, help="Minimum tool-call logit margin.")
    parser.add_argument("--needle-recall", type=float, help="Long-context needle recall [0, 1].")
    parser.add_argument("--max-kl", type=float, default=0.05)
    parser.add_argument("--min-top1", type=float, default=0.95)
    parser.add_argument("--min-tool-margin", type=float, default=0.5)
    parser.add_argument("--min-needle-recall", type=float, default=0.95)
    parser.add_argument("--out", type=Path, help="Write JSON receipt to this path.")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    try:
        if args.verify or args.qualify:
            if args.qualify and (args.verify or not args.evidence):
                parser.error("use --qualify with --evidence and without --verify")
            data = json.loads((args.verify or args.qualify).read_text(encoding="utf-8"))
            if args.qualify:
                ok = qualifies(data, args.evidence)
                print("PASS" if ok else "UNQUALIFIED")
            else:
                ok = verify_receipt(data)
                print("VALID" if ok else "INVALID")
            return 0 if ok else 1
        metrics = (args.kl, args.top1, args.tool_margin, args.needle_recall)
        options = dict(name=args.name, max_kl=args.max_kl, min_top1=args.min_top1,
                       min_tool_margin=args.min_tool_margin, min_needle_recall=args.min_needle_recall,
                       model_id=args.model_id, quant_mode=args.quant_mode)
        if args.evidence:
            if any(value is not None for value in metrics):
                parser.error("cannot combine --evidence with imported scores")
            receipt = score_evidence(args.evidence, **options)
        else:
            if None in metrics:
                parser.error("provide --evidence or all four metrics")
            receipt = build_quality_receipt(kl_divergence=args.kl, top1_agreement=args.top1,
                tool_call_logit_margin=args.tool_margin, needle_recall=args.needle_recall, **options)
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError, AttributeError) as exc:
        parser.error(str(exc))
    rendered = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
