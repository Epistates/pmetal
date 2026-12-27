"""Build only the distributed layer assignment solver and its offline allocation probe."""

import subprocess
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory() as directory:
    binary = Path(directory) / "probe"
    subprocess.run(
        [
            "rustc",
            "--edition=2024",
            "-O",
            "challenges/dist-layer-assignment/probe.rs",
            "-o",
            binary,
        ],
        check=True,
    )
    subprocess.run([binary], check=True)
