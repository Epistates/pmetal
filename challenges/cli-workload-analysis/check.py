"""Build only the pure-std workload benchmark length and throughput math and their offline allocation probe."""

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
            "challenges/cli-workload-analysis/probe.rs",
            "-o",
            binary,
        ],
        check=True,
    )
    subprocess.run([binary], check=True)
