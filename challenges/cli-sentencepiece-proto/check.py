"""Build the offline anyhow shim and the pure-std SentencePiece probe, then run it."""

import subprocess
import tempfile
from pathlib import Path

CHALLENGE = Path("challenges/cli-sentencepiece-proto")

with tempfile.TemporaryDirectory() as directory:
    tmp = Path(directory)
    shim = tmp / "libanyhow.rlib"
    binary = tmp / "probe"
    subprocess.run(
        [
            "rustc",
            "--edition=2024",
            "-O",
            "--crate-type=rlib",
            "--crate-name=anyhow",
            str(CHALLENGE / "anyhow_shim.rs"),
            "-o",
            str(shim),
        ],
        check=True,
    )
    subprocess.run(
        [
            "rustc",
            "--edition=2024",
            "-O",
            "--extern",
            f"anyhow={shim}",
            str(CHALLENGE / "probe.rs"),
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([binary], check=True)
