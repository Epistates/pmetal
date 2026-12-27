"""Build hermetic serde_json/thiserror shims and the offline shard-index probe, then run it."""

import subprocess
import tempfile
from pathlib import Path

CHALLENGE = Path("challenges/core-safetensors-index")

with tempfile.TemporaryDirectory() as directory:
    out = Path(directory)

    def rustc(*args):
        subprocess.run(
            ["rustc", "--edition=2024", "-O", *map(str, args), "--out-dir", out],
            check=True,
        )

    rustc(
        "--crate-type",
        "rlib",
        "--crate-name",
        "serde_json",
        CHALLENGE / "serde_json_shim.rs",
    )
    rustc(
        "--crate-type",
        "proc-macro",
        "--crate-name",
        "thiserror",
        CHALLENGE / "thiserror_shim.rs",
    )
    thiserror = next(out.glob("libthiserror.*"))
    binary = out / "probe"
    subprocess.run(
        [
            "rustc",
            "--edition=2024",
            "-O",
            CHALLENGE / "probe.rs",
            "--extern",
            f"serde_json={out / 'libserde_json.rlib'}",
            "--extern",
            f"thiserror={thiserror}",
            "-L",
            f"dependency={out}",
            "-o",
            binary,
        ],
        check=True,
    )
    subprocess.run([binary], check=True)
