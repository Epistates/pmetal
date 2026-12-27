"""Compile and run the dynamic_plan.rs probe for each configured seed."""

import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path.cwd().resolve()
CHALLENGE_DIR = ROOT / "challenges" / "gguf-dynamic-budget"
PROBE_PATH = CHALLENGE_DIR / "probe.rs"
SEEDS = (7, 19, 31, 47)


def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        binary = Path(directory) / "probe"
        subprocess.run(
            ["rustc", "--edition=2024", "-O", str(PROBE_PATH), "-o", str(binary)],
            check=True,
        )
        samples = []
        for seed in SEEDS:
            proc = subprocess.run(
                [str(binary), str(seed)],
                check=True,
                stdout=subprocess.PIPE,
                text=True,
            )
            metrics = json.loads(proc.stdout.strip())
            samples.append({"seed": seed, "metrics": metrics})

    print(json.dumps({"samples": samples}, separators=(",", ":")))


if __name__ == "__main__":
    main()
