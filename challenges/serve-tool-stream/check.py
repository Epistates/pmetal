"""Build only the production tool-call stream scanner and its offline probe."""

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
            "challenges/serve-tool-stream/probe.rs",
            "-o",
            binary,
        ],
        check=True,
    )
    subprocess.run([binary], check=True)
