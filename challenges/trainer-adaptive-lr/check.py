"""Build only the pure-std adaptive LR controller core and its offline 5-seed probe."""

import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path.cwd().resolve()
PROBE_PATH = ROOT / "challenges" / "trainer-adaptive-lr" / "probe.rs"

with tempfile.TemporaryDirectory() as directory:
    binary = Path(directory) / "probe"
    subprocess.run(
        ["rustc", "--edition=2024", "-O", str(PROBE_PATH), "-o", str(binary)],
        check=True,
    )
    out = subprocess.run([str(binary)], check=True, stdout=subprocess.PIPE, text=True)
    payload = json.loads(out.stdout)
    assert isinstance(payload, dict) and "samples" in payload and "receipt" in payload
    json.loads(payload["receipt"])
    print(json.dumps(payload, separators=(",", ":")))
