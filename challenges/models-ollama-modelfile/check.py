"""Build the std-only thiserror stand-in, then the Modelfile allocation probe, and run it."""

import subprocess
import tempfile
from pathlib import Path

CHALLENGE = Path("challenges/models-ollama-modelfile")

with tempfile.TemporaryDirectory() as directory:
    tmp = Path(directory)
    subprocess.run(
        [
            "rustc",
            "--edition=2024",
            "--crate-type=proc-macro",
            "--crate-name=thiserror",
            "-O",
            str(CHALLENGE / "thiserror_shim.rs"),
            "--out-dir",
            str(tmp),
        ],
        check=True,
    )
    libs = sorted(p for p in tmp.glob("libthiserror.*") if p.suffix in (".dylib", ".so", ".dll"))
    if len(libs) != 1:
        raise RuntimeError(f"expected one thiserror stand-in library, found {libs}")
    binary = tmp / "probe"
    subprocess.run(
        [
            "rustc",
            "--edition=2024",
            "-O",
            "--extern",
            f"thiserror={libs[0]}",
            str(CHALLENGE / "probe.rs"),
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([binary], check=True)
