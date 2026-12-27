"""Build only the production PyTorch pickle arena loader and its offline probe."""

import subprocess
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory() as directory:
    core_rlib = Path(directory) / "libpmetal_core.rlib"
    binary = Path(directory) / "probe"
    subprocess.run(
        [
            "rustc",
            "--edition=2024",
            "--crate-name",
            "pmetal_core",
            "--crate-type",
            "rlib",
            "-O",
            "challenges/hub-pickle-arena/pmetal_core_stub.rs",
            "-o",
            core_rlib,
        ],
        check=True,
    )
    subprocess.run(
        [
            "rustc",
            "--edition=2024",
            "-O",
            "challenges/hub-pickle-arena/probe.rs",
            "--extern",
            f"pmetal_core={core_rlib}",
            "-o",
            binary,
        ],
        check=True,
    )
    subprocess.run([binary], check=True)
