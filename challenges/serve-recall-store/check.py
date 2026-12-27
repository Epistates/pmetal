"""Build and run the offline recall index probe across all challenge seeds."""

import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path.cwd().resolve()
PROBE_PATH = ROOT / "challenges" / "serve-recall-store" / "probe.rs"
SEEDS = (5, 15, 25, 35)
METRIC_KEYS = ("alloc_bytes", "serialized_bytes", "accepted_drafts")
RECEIPT_SCHEMA = "pmetal.challenge_receipt.v1"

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
        lines = [line for line in proc.stdout.splitlines() if line.strip()]
        if len(lines) != 1:
            raise RuntimeError(f"seed {seed}: expected 1 output line, got {len(lines)}")
        row = json.loads(lines[0])
        if row.get("seed") != seed:
            raise RuntimeError(f"seed mismatch: expected {seed}, got {row.get('seed')!r}")
        metrics = {key: row[key] for key in METRIC_KEYS}
        samples.append({"seed": seed, "metrics": metrics})

receipt = json.dumps(
    {
        "schema": RECEIPT_SCHEMA,
        "challenge": "serve-recall-store",
        "samples": samples,
    },
    separators=(",", ":"),
)
print(json.dumps({"samples": samples, "receipt": receipt}, separators=(",", ":")))
