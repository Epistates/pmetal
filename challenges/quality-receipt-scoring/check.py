"""Measure tracemalloc peak bytes and verify scripts/quality_receipt.py with a Decimal oracle."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import math
import random
import sys
import tempfile
import tracemalloc
from decimal import Decimal, localcontext
from pathlib import Path


def load_module():
    path = Path("scripts/quality_receipt.py")
    spec = importlib.util.spec_from_file_location("quality_receipt", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["quality_receipt"] = module
    spec.loader.exec_module(module)
    return module


def decimal_softmax(logits: list[float]) -> list[float]:
    with localcontext() as ctx:
        ctx.prec = 80
        vals = [Decimal(float(x)) for x in logits]
        peak = max(vals)
        exps = [(v - peak).exp() for v in vals]
        denom = sum(exps, Decimal(0))
        return [float(e / denom) for e in exps]


def decimal_kl_from_probs(p: list[float], q: list[float], eps: float = 1e-12) -> float:
    with localcontext() as ctx:
        ctx.prec = 80
        d_eps = Decimal(float(eps))
        total = Decimal(0)
        for pi, qi in zip(p, q):
            dp = Decimal(float(pi))
            dq = Decimal(float(qi))
            if dp > 0:
                total += dp * (dp / max(dq, d_eps)).ln()
        return float(total)


def decimal_kl_and_top1_from_logits(
    ref_rows: list[list[float]], cand_rows: list[list[float]]
) -> tuple[float, float]:
    with localcontext() as ctx:
        ctx.prec = 80
        kl_sum = Decimal(0)
        agree = 0
        for ref, cand in zip(ref_rows, cand_rows):
            r = [Decimal(float(x)) for x in ref]
            c = [Decimal(float(x)) for x in cand]
            rm = max(r)
            cm = max(c)
            r_exp = [(x - rm).exp() for x in r]
            c_exp = [(x - cm).exp() for x in c]
            r_z = sum(r_exp, Decimal(0))
            c_z = sum(c_exp, Decimal(0))
            r_logz = r_z.ln()
            c_logz = c_z.ln()
            lp = [x - rm - r_logz for x in r]
            lq = [x - cm - c_logz for x in c]
            row_kl = sum(((e / r_z) * (a - b) for e, a, b in zip(r_exp, lp, lq)), Decimal(0))
            if row_kl > 0:
                kl_sum += row_kl
            ref_top = max(range(len(ref)), key=ref.__getitem__)
            cand_top = max(range(len(cand)), key=cand.__getitem__)
            if ref_top == cand_top:
                agree += 1
        n = Decimal(len(ref_rows))
        return float(kl_sum / n), float(Decimal(agree) / n)


def decimal_mean_row_kl_and_top1(
    ref_rows: list[list[float]], cand_rows: list[list[float]]
) -> tuple[float, float]:
    with localcontext() as ctx:
        ctx.prec = 80
        total = Decimal(0)
        agree = 0
        for ref, cand in zip(ref_rows, cand_rows):
            r_kl, r_top1 = decimal_kl_and_top1_from_logits([ref], [cand])
            total += Decimal(r_kl)
            agree += int(r_top1)
        n = len(ref_rows)
        return float(total / Decimal(n)), agree / n


def assert_raises_value_error(fn, label: str) -> None:
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"{label}: expected ValueError")


def build_pass_inputs(seed: int, vocab: int, n_rows: int):
    rng = random.Random(seed)
    ref_rows = [
        [round(rng.uniform(-10.0, 10.0), 4) for _ in range(vocab)] for _ in range(n_rows)
    ]
    cand_rows = [
        [round(x + rng.uniform(-0.25, 0.25), 4) for x in row] for row in ref_rows
    ]
    extreme_ref = [
        [-1000.0, 1000.0],
        [1000.0, -1000.0],
        [1000.0, 999.2, 998.5, -1000.0],
        [-1000.0, -999.5, -999.9, -999.2],
        [1000.0, 999.7, 999.1, 0.0, -1000.0],
    ]
    extreme_cand = [
        [-1000.0, 1000.0],
        [-1000.0, 1000.0],
        [999.8, 999.4, 998.1, -999.5],
        [-999.8, -999.4, -1000.0, -999.1],
        [999.5, 1000.0, 999.0, -1000.0, 1000.0],
    ]

    # Passing paired_logits_v1 JSONL evidence satisfying standard thresholds.
    pass_lines = []
    pass_ref = []
    pass_cand = []
    min_tool_margin = math.inf
    for i in range(6):
        base = [round(rng.uniform(-4.0, 4.0), 4) for _ in range(vocab)]
        tool_tok = i % vocab
        base[tool_tok] = 6.5
        cand = [round(x + rng.uniform(-0.015, 0.015), 4) for x in base]
        pass_ref.append(base)
        pass_cand.append(cand)
        item = {
            "id": f"logits-{i}",
            "kind": "logits",
            "reference": base,
            "candidate": cand,
        }
        if i % 2 == 0:
            item["tool_token"] = tool_tok
            margin = cand[tool_tok] - max(v for j, v in enumerate(cand) if j != tool_tok)
            min_tool_margin = min(min_tool_margin, margin)
        pass_lines.append(json.dumps(item, separators=(",", ":"), allow_nan=False))
    for i in range(4):
        token = f"needle-{seed & 0xffff:x}-{i}"
        pass_lines.append(
            json.dumps(
                {
                    "id": f"needle-{i}",
                    "kind": "needle",
                    "expected": token,
                    "actual": token,
                },
                separators=(",", ":"),
                allow_nan=False,
            )
        )
    pass_bytes = ("\n".join(pass_lines) + "\n").encode("utf-8")

    # Failing/extreme paired_logits_v1 JSONL evidence.
    fail_ref = [[1000.0, 999.0, -1000.0, 0.0], [-1000.0, 1000.0, 0.0, -500.0]]
    fail_cand = [[-1000.0, 1000.0, 999.0, 0.0], [1000.0, -1000.0, 0.0, -500.0]]
    fail_lines = [
        json.dumps(
            {
                "id": "ext-0",
                "kind": "logits",
                "reference": fail_ref[0],
                "candidate": fail_cand[0],
                "tool_token": 0,
            },
            separators=(",", ":"),
            allow_nan=False,
        ),
        json.dumps(
            {
                "id": "ext-1",
                "kind": "logits",
                "reference": fail_ref[1],
                "candidate": fail_cand[1],
            },
            separators=(",", ":"),
            allow_nan=False,
        ),
        json.dumps(
            {
                "id": "needle-miss",
                "kind": "needle",
                "expected": "alpha",
                "actual": "beta",
            },
            separators=(",", ":"),
            allow_nan=False,
        ),
    ]
    fail_bytes = ("\n".join(fail_lines) + "\n").encode("utf-8")

    return (
        ref_rows,
        cand_rows,
        extreme_ref,
        extreme_cand,
        pass_bytes,
        pass_ref,
        pass_cand,
        min_tool_margin,
        fail_bytes,
        fail_ref,
        fail_cand,
    )


def run_pass(mod, seed: int, vocab: int, n_rows: int) -> int:
    (
        ref_rows,
        cand_rows,
        extreme_ref,
        extreme_cand,
        pass_bytes,
        pass_ref,
        pass_cand,
        min_tool_margin,
        fail_bytes,
        fail_ref,
        fail_cand,
    ) = build_pass_inputs(seed, vocab, n_rows)

    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        pass_path = tmp / "pass_evidence.jsonl"
        pass_path.write_bytes(pass_bytes)
        fail_path = tmp / "fail_evidence.jsonl"
        fail_path.write_bytes(fail_bytes)

        stdout_buf = io.StringIO()
        tracemalloc.start()
        try:
            with contextlib.redirect_stdout(stdout_buf):
                rc = mod.run_self_test()
            batch_kl, batch_top1 = mod.kl_and_top1_from_logits(ref_rows, cand_rows)
            ext_results = [
                mod.kl_and_top1_from_logits([r], [c])
                for r, c in zip(extreme_ref, extreme_cand)
            ]
            sm = mod.softmax(ref_rows[0])
            sm_shifted = mod.softmax([x + 1000.0 for x in ref_rows[0]])
            p_vec = mod.softmax(ref_rows[0][:8])
            q_vec = mod.softmax(cand_rows[0][:8])
            prob_kl = mod.kl_divergence_from_probs(p_vec, q_vec)

            pass_receipt = mod.score_evidence(
                pass_path, "pass_replay", "test-model", "fp16"
            )
            pass_verified = mod.verify_receipt(pass_receipt)
            pass_qualified = mod.qualifies(pass_receipt, pass_path)

            fail_receipt = mod.score_evidence(
                fail_path, "fail_replay", "test-model", "q4"
            )
            fail_verified = mod.verify_receipt(fail_receipt)
            fail_qualified = mod.qualifies(fail_receipt, fail_path)

            canonical = mod.canonical_json_bytes({"b": 2, "a": 1})
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        # Verify self-test output and return code.
        assert rc == 0, f"run_self_test returned {rc}"
        assert "self-test OK" in stdout_buf.getvalue()
        assert canonical == b'{"a":1,"b":2}', f"canonical JSON mismatch: {canonical!r}"

        # Independent Decimal oracle checks (max_err <= 1e-10).
        dec_kl, dec_top1 = decimal_kl_and_top1_from_logits(ref_rows, cand_rows)
        assert abs(batch_kl - dec_kl) <= 1e-10, (
            f"batch KL drift: actual={batch_kl}, oracle={dec_kl}"
        )
        assert abs(batch_top1 - dec_top1) <= 1e-12, (
            f"batch top1 drift: actual={batch_top1}, oracle={dec_top1}"
        )

        for idx, ((act_kl, act_top1), r, c) in enumerate(
            zip(ext_results, extreme_ref, extreme_cand)
        ):
            exp_kl, exp_top1 = decimal_kl_and_top1_from_logits([r], [c])
            assert abs(act_kl - exp_kl) <= 1e-10, (
                f"extreme[{idx}] KL drift: actual={act_kl}, oracle={exp_kl}"
            )
            assert act_top1 == exp_top1, (
                f"extreme[{idx}] top1 drift: actual={act_top1}, oracle={exp_top1}"
            )

        dec_sm = decimal_softmax(ref_rows[0])
        assert max(abs(a - b) for a, b in zip(sm, dec_sm)) <= 1e-12
        assert max(abs(a - b) for a, b in zip(sm, sm_shifted)) <= 1e-12
        assert abs(sum(sm) - 1.0) <= 1e-12

        dec_prob_kl = decimal_kl_from_probs(p_vec, q_vec)
        assert abs(prob_kl - dec_prob_kl) <= 1e-10, (
            f"prob KL drift: actual={prob_kl}, oracle={dec_prob_kl}"
        )

        # Verify passing score_evidence replay schema, digest, and Decimal oracle.
        assert pass_receipt["schema"] == mod.RECEIPT_SCHEMA
        assert pass_receipt["source"] == "paired_logits_v1"
        assert pass_receipt["passed"] is True
        assert pass_verified is True
        assert pass_qualified is True
        assert pass_receipt["evidence_sha256"] == hashlib.sha256(pass_bytes).hexdigest()
        assert pass_receipt["counts"] == {
            "positions": 6,
            "needles": 4,
            "tools": 3,
            "vocab": vocab,
        }
        pass_dec_kl, pass_dec_top1 = decimal_mean_row_kl_and_top1(pass_ref, pass_cand)
        assert abs(pass_receipt["metrics"]["kl_divergence"] - pass_dec_kl) <= 1e-8
        assert abs(pass_receipt["metrics"]["top1_agreement"] - pass_dec_top1) <= 1e-6
        assert (
            abs(pass_receipt["metrics"]["tool_call_logit_margin"] - min_tool_margin)
            <= 1e-6
        )
        assert pass_receipt["metrics"]["needle_recall"] == 1.0

        # Tamper detection on replayed receipt.
        tampered = json.loads(json.dumps(pass_receipt))
        tampered["metrics"]["kl_divergence"] = 0.0
        assert mod.verify_receipt(tampered) is False
        assert mod.qualifies(tampered, pass_path) is False

        # Verify failing/extreme replay schema and Decimal oracle.
        assert fail_receipt["source"] == "paired_logits_v1"
        assert fail_receipt["passed"] is False
        assert fail_verified is True
        assert fail_qualified is False
        assert fail_receipt["evidence_sha256"] == hashlib.sha256(fail_bytes).hexdigest()
        assert fail_receipt["counts"] == {
            "positions": 2,
            "needles": 1,
            "tools": 1,
            "vocab": 4,
        }
        fail_dec_kl, fail_dec_top1 = decimal_mean_row_kl_and_top1(fail_ref, fail_cand)
        assert abs(fail_receipt["metrics"]["kl_divergence"] - fail_dec_kl) <= 1e-8
        assert abs(fail_receipt["metrics"]["top1_agreement"] - fail_dec_top1) <= 1e-6
        assert fail_receipt["metrics"]["needle_recall"] == 0.0

        # Fail-closed NaN/Inf and schema validation checks.
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            assert_raises_value_error(
                lambda v=bad_val: mod.canonical_json_bytes({"x": v}),
                "canonical_json_bytes non-finite",
            )
            assert_raises_value_error(
                lambda v=bad_val: mod.compute_digest({"x": v}),
                "compute_digest non-finite",
            )
            assert_raises_value_error(
                lambda v=bad_val: mod.kl_and_top1_from_logits([[v, 1.0]], [[1.0, 2.0]]),
                "kl_and_top1 non-finite ref",
            )
            assert_raises_value_error(
                lambda v=bad_val: mod.kl_and_top1_from_logits([[1.0, 2.0]], [[v, 1.0]]),
                "kl_and_top1 non-finite cand",
            )
            assert_raises_value_error(
                lambda v=bad_val: mod.build_quality_receipt("bad", v, 1.0, 1.0, 1.0),
                "build_quality_receipt non-finite kl",
            )
            assert_raises_value_error(
                lambda v=bad_val: mod.build_quality_receipt("bad", 0.01, v, 1.0, 1.0),
                "build_quality_receipt non-finite top1",
            )
            assert_raises_value_error(
                lambda v=bad_val: mod.build_quality_receipt("bad", 0.01, 1.0, v, 1.0),
                "build_quality_receipt non-finite margin",
            )
            assert_raises_value_error(
                lambda v=bad_val: mod.build_quality_receipt("bad", 0.01, 1.0, 1.0, v),
                "build_quality_receipt non-finite recall",
            )

        assert_raises_value_error(
            lambda: mod.kl_and_top1_from_logits([[True, 1.0]], [[1.0, 2.0]]),
            "bool logit rejection",
        )
        assert_raises_value_error(
            lambda: mod.kl_and_top1_from_logits([[1.0]], [[1.0]]),
            "single-token logit rejection",
        )
        assert_raises_value_error(
            lambda: mod.build_quality_receipt("neg", -0.01, 1.0, 1.0, 1.0),
            "negative KL rejection",
        )
        assert_raises_value_error(
            lambda: mod.build_quality_receipt("oob", 0.01, 1.2, 1.0, 1.0),
            "out-of-range top1 rejection",
        )

        # JSONL containing NaN logits must fail closed in score_evidence.
        nan_path = tmp / "nan_evidence.jsonl"
        nan_path.write_text(
            '{"id":"l0","kind":"logits","reference":[NaN,1.0],"candidate":[1.0,2.0],"tool_token":0}\n'
            '{"id":"n0","kind":"needle","expected":"ok","actual":"ok"}\n',
            encoding="utf-8",
        )
        assert_raises_value_error(
            lambda: mod.score_evidence(nan_path, "nan_ev", "m", "fp16"),
            "score_evidence NaN logits rejection",
        )

        # Duplicate IDs and bool tool_token must fail closed.
        dup_path = tmp / "dup_evidence.jsonl"
        dup_path.write_text(
            '{"id":"d0","kind":"logits","reference":[1.0,0.0],"candidate":[1.0,0.0],"tool_token":0}\n'
            '{"id":"d0","kind":"needle","expected":"ok","actual":"ok"}\n',
            encoding="utf-8",
        )
        assert_raises_value_error(
            lambda: mod.score_evidence(dup_path, "dup_ev", "m", "fp16"),
            "score_evidence duplicate ID rejection",
        )
        bool_tok_path = tmp / "bool_tok.jsonl"
        bool_tok_path.write_text(
            '{"id":"b0","kind":"logits","reference":[1.0,0.0],"candidate":[1.0,0.0],"tool_token":true}\n'
            '{"id":"n0","kind":"needle","expected":"ok","actual":"ok"}\n',
            encoding="utf-8",
        )
        assert_raises_value_error(
            lambda: mod.score_evidence(bool_tok_path, "bool_ev", "m", "fp16"),
            "score_evidence bool tool_token rejection",
        )

        assert peak > 0, "expected positive tracemalloc peak bytes"
        return peak


def main() -> int:
    mod = load_module()
    # Two consecutive fresh tracemalloc runs in the same process.
    peak_a = run_pass(mod, 0x51A7_C0DE_0001, 64, 12)
    peak_b = run_pass(mod, 0xD1B5_4A32_0002, 256, 8)
    print(json.dumps({"score": peak_a + peak_b}, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
