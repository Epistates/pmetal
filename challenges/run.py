"""Find and run PMetal challenges with Python 3.11+ and optional rustc."""

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def catalog():
    entries = {}
    for folder in sorted((ROOT / "challenges").iterdir()):
        if not folder.is_dir() or folder.name.startswith((".", "_")):
            continue
        manifest = folder / "aptllm.json"
        if not manifest.exists() and not (folder / "check.py").exists():
            continue
        spec = json.loads(manifest.read_text(encoding="utf-8"))
        check = f"challenges/{folder.name}/check.py"
        if spec["evaluate"] != ["python3", "-I", "-B", check] or check not in spec["inputs"]:
            raise ValueError(f"{manifest}: expected isolated Python evaluator listed in inputs")
        for path in [spec["solution"], *spec["inputs"], folder / "README.md"]:
            if not (ROOT / path).is_file():
                raise ValueError(f"{manifest}: missing {path}")
        entries[folder.name] = spec
    if not entries:
        raise ValueError("No challenges found")
    return entries


def _check_metrics(rules, metrics, label=""):
    if not isinstance(metrics, dict):
        raise ValueError(f"{label}expected metrics object, got {type(metrics).__name__}")
    expected_keys = {rule["name"] for rule in rules}
    actual_keys = set(metrics.keys())
    if actual_keys != expected_keys:
        raise ValueError(
            f"{label}metric key mismatch: expected {sorted(expected_keys)}, got {sorted(actual_keys)}"
        )
    for rule in rules:
        name = rule["name"]
        value = metrics[name]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{label}invalid {name}: {value!r}")
        if not rule.get("min", -math.inf) <= value <= rule.get("max", math.inf):
            raise ValueError(f"{label}{name} outside required limits: {value}")


def check_result(spec, output):
    result = json.loads(output)
    if not isinstance(result, dict):
        raise ValueError(f"expected JSON object, got {type(result).__name__}")
    if "receiptSchema" in spec and "receipt" in result:
        receipt = result["receipt"]
        if not isinstance(receipt, str):
            raise ValueError("receipt must be a JSON string")
        json.loads(receipt)
    rules = spec.get("criteria")
    seeds = spec.get("seeds")
    if seeds is not None:
        if not rules:
            raise ValueError("repeated seeds require criteria")
        samples = result.get("samples")
        if not isinstance(samples, list):
            raise ValueError("expected samples list for seeded challenge")
        if len(samples) != len(seeds):
            raise ValueError(f"expected {len(seeds)} samples, got {len(samples)}")
        expected_seeds = set(seeds)
        seen_seeds = set()
        by_seed = {}
        for row in samples:
            if not isinstance(row, dict) or "seed" not in row or "metrics" not in row:
                raise ValueError("each sample must contain 'seed' and 'metrics'")
            seed = row["seed"]
            if type(seed) is not int or seed not in expected_seeds or seed in seen_seeds:
                raise ValueError(f"unexpected or duplicate seed: {seed!r}")
            seen_seeds.add(seed)
            _check_metrics(rules, row["metrics"], label=f"seed {seed}: ")
            by_seed[seed] = row["metrics"]
        means = {
            rule["name"]: sum(by_seed[s][rule["name"]] for s in seeds) / len(seeds)
            for rule in rules
        }
        _check_metrics(rules, means, label="mean: ")
        return means
    if rules:
        if "metrics" not in result:
            raise ValueError("expected metrics object")
        metrics = result["metrics"]
        _check_metrics(rules, metrics)
        return metrics
    if "score" not in result:
        raise ValueError("expected score")
    score = result["score"]
    if type(score) not in (int, float) or not math.isfinite(score):
        raise ValueError(f"invalid score: {score!r}")
    return {"score": score}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--list", action="store_true", help="list without running (default)")
    group.add_argument("--all", action="store_true", help="run every challenge")
    group.add_argument("--python-only", action="store_true", help="run without Rust")
    parser.add_argument("--search", help="filter the list by topic, name or file")
    parser.add_argument("names", nargs="*", help="one or more challenge names")
    args = parser.parse_args()
    if args.names and (args.all or args.python_only or args.list or args.search):
        parser.error("pass names or a selection option")
    if args.search and (args.all or args.python_only):
        parser.error("--search only filters the list")
    try:
        entries = catalog()
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    for name in args.names:
        if name not in entries:
            parser.error(f"unknown challenge {name!r}, use --list")
    failures = []
    for name in args.names or entries:
        spec = entries[name]
        rust = spec["solution"].endswith(".rs")
        if args.python_only and rust:
            continue
        if not (args.names or args.all or args.python_only):
            text = f"{name:30} {'Rust' if rust else 'Python':6}  {spec['title']}  {spec['solution']}"
            if not args.search or args.search.casefold() in (text + spec["objective"]).casefold():
                print(text)
            continue
        if rust and not shutil.which("rustc"):
            parser.error("install Rust via rustup or run --python-only")
        print(f"{name}  {spec['solution']}", flush=True)
        try:
            proc = subprocess.run(
                [sys.executable, *spec["evaluate"][1:]], cwd=ROOT, check=True,
                stdout=subprocess.PIPE, text=True, timeout=spec["timeoutMs"] / 1000,
            )
            metrics = check_result(spec, proc.stdout)
            print(f"  {spec['metric']} ({spec['direction']})  {json.dumps(metrics)}")
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
            failures.append(name)
            print(f"{name} failed: {exc}", file=sys.stderr)
    if failures:
        print("Failed challenges:", ", ".join(failures), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
