"""Build only the production host AdamW module and its offline numerical probe."""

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
            "challenges/host-adamw-step/probe.rs",
            "-o",
            binary,
        ],
        check=True,
    )
    subprocess.run([binary], check=True)
