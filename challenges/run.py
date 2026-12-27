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


def check_result(spec, output):
    result = json.loads(output)
    rules = spec.get("criteria")
    metrics = result["metrics"] if rules else result
    for rule in rules or [{"name": "score"}]:
        name = rule["name"]
        value = metrics[name]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"invalid {name}: {value!r}")
        if not rule.get("min", -math.inf) <= value <= rule.get("max", math.inf):
            raise ValueError(f"{name} outside required limits: {value}")
    return metrics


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
