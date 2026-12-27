"""Exercise the exact release staging step with local, unsigned fixture files."""

import hashlib
from pathlib import Path
import subprocess
import tempfile
import textwrap
import unittest

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/release.yml"
STEP = textwrap.dedent(
    WORKFLOW.read_text().split("      - name: Prepare release assets\n        run: |\n", 1)[1]
    .split("\n      - name:", 1)[0]
)
CLI = "pmetal-0.10.0-aarch64-apple-darwin.tar.gz"
WHEEL = "pmetal-0.10.0-cp310-abi3-macosx_14_0_arm64.whl"
GUI = "PMetal-0.10.0-aarch64-apple-darwin-PMetal.dmg"
LIB = "mlx.metallib"


class ReleaseAssets(unittest.TestCase):
    def stage(self, gui=GUI, omit=None, duplicate=False, corrupt=False):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            assets = root / "release-artifacts"
            for name in (CLI, gui, LIB, WHEEL):
                if name == omit:
                    continue
                folder = assets / name.split(".")[0]
                folder.mkdir(parents=True, exist_ok=True)
                content = name.encode()
                (folder / name).write_bytes(content)
                if name != WHEEL:
                    digest = hashlib.sha256(content).hexdigest()
                    (folder / (name + ".sha256")).write_text(f"{digest}  {name}\n")
                if corrupt and name == LIB:
                    (folder / name).write_bytes(b"changed")
            if duplicate:
                (assets / "extra").mkdir()
                (assets / "extra" / LIB).write_bytes(b"other")
            result = subprocess.run(["bash", "-c", STEP], cwd=root, capture_output=True, text=True)
            if omit or duplicate or corrupt:
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("::error::", result.stdout)
            else:
                self.assertEqual(result.returncode, 0, result.stderr)
                sums = (root / "final-release/SHA256SUMS").read_text().splitlines()
                self.assertCountEqual(sums, [
                    f"{hashlib.sha256(name.encode()).hexdigest()}  ./{name}"
                    for name in (CLI, gui, LIB, WHEEL)
                ])

    def test_release_and_fallback(self):
        self.stage()
        self.stage(gui="PMetal-0.10.0-aarch64-apple-darwin-app.tar.gz")

    def test_incomplete_or_ambiguous_release(self):
        for missing in (CLI, GUI, LIB, WHEEL):
            with self.subTest(missing=missing):
                self.stage(omit=missing)
        self.stage(duplicate=True)
        self.stage(corrupt=True)
