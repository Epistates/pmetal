#!/usr/bin/env python3
"""Check default library features without Cargo unifying unrelated workspace members."""

import json
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    workspace = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--format-version", "1", "--locked", "--no-deps"], cwd=root,
    ))
    failures = []
    packages = sorted(p["name"] for p in workspace["packages"]
                      if p["id"] in workspace["workspace_members"])
    # A workspace check can unify every optional dependency. Inspect the
    # production dependency graph for each public facade configuration alone.
    optional = {"pmetal-image", "pmetal-video", "pmetal-music", "pmetal-speech",
                "pmetal-vocoder", "pmetal-distributed"}
    for features in ("default", "serve", "product"):
        flags = [] if features == "default" else ["--no-default-features", "--features", features]
        tree = subprocess.check_output(
            ["cargo", "tree", "--locked", "-p", "pmetal", "--edges", "normal",
             "--prefix", "none", "--format", "{p}", *flags], cwd=root, text=True,
        )
        names = {line.split()[0] for line in tree.splitlines() if line}
        expected = optional if features == "product" else set()
        if names & optional != expected or ("pmetal-serve" in names) != (features != "default"):
            print(f"Unexpected {features} dependencies {sorted(names & (optional | {'pmetal-serve'}))}",
                  file=sys.stderr)
            failures.append(f"pmetal/{features}")
    # Fuzzing uses the CPU-only data library. Building the whole workspace
    # or its tests can supply pmetal-runtime through another dependency.
    if subprocess.run(
        ["cargo", "check", "--locked", "--profile", "ci", "--lib", "-p", "pmetal-data",
         "--no-default-features"], cwd=root,
    ).returncode:
        failures.append("pmetal-data/no-default-features")
    for name in packages:
        print(f"Checking {name} independently", flush=True)
        result = subprocess.run(
            ["cargo", "check", "--locked", "--profile", "ci", "--lib", "-p", name],
            cwd=root,
        )
        if result.returncode:
            failures.append(name)
    if failures:
        print("Failed independent builds for " + ", ".join(failures), file=sys.stderr)
        return 1
    print(f"Checked {len(packages)} independent workspace library builds")
    return 0


if __name__ == "__main__":
    sys.exit(main())
