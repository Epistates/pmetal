"""Build only the pure-std prefix radix index and its offline multi-seed probe."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

SEEDS = (3, 17, 41, 73)
PROBE = "challenges/cache-radix-prefix/probe.rs"

with tempfile.TemporaryDirectory() as directory:
    binary = Path(directory) / "probe"
    subprocess.run(
        ["rustc", "--edition=2024", "-O", PROBE, "-o", str(binary)],
        check=True,
    )
    out = subprocess.run(
        [str(binary), *map(str, SEEDS)],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    ).stdout

result = json.loads(out)
samples = result["samples"]
if [row["seed"] for row in samples] != list(SEEDS):
    sys.exit(f"unexpected seeds in probe output: {out!r}")
for row in samples:
    metrics = row["metrics"]
    if set(metrics) != {"alloc_bytes", "live_bytes_leak"}:
        sys.exit(f"unexpected metric keys: {sorted(metrics)}")
    if metrics["live_bytes_leak"] != 0:
        sys.exit(f"seed {row['seed']}: leaked {metrics['live_bytes_leak']} live bytes")
print(json.dumps({"samples": samples}, separators=(",", ":")))
