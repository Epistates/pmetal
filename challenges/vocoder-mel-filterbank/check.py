"""Build only the mel filterbank module and its offline allocation probe."""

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
            "challenges/vocoder-mel-filterbank/probe.rs",
            "-o",
            binary,
        ],
        check=True,
    )
    subprocess.run([binary], check=True)
