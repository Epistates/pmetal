"""Tests for scripts/update_homebrew_tap.py."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parent / "update_homebrew_tap.py"

OLD_CLI_SHA = "a" * 64
OLD_DMG_SHA = "b" * 64
NEW_CLI_SHA = "1" * 64
NEW_DMG_SHA = "2" * 64
WHEEL_SHA = "3" * 64
METALLIB_SHA = "4" * 64

FORMULA_TEMPLATE = f'''class Pmetal < Formula
  desc "LLM fine-tuning, inference, and serving framework for Apple Silicon"
  homepage "https://github.com/Epistates/pmetal"
  url "https://github.com/Epistates/pmetal/releases/download/v0.11.0/pmetal-v0.11.0-aarch64-apple-darwin.tar.gz"
  sha256 "{OLD_CLI_SHA}"
  license any_of: ["MIT", "Apache-2.0"]

  def caveats
    <<~EOS
      Keep this untouched.
    EOS
  end
end
'''

CASK_TEMPLATE = f'''cask "pmetal" do
  version "0.11.0"
  sha256 "{OLD_DMG_SHA}"

  url "https://github.com/Epistates/pmetal/releases/download/v#{{version}}/PMetal-v#{{version}}-aarch64-apple-darwin-PMetal.dmg"
  name "PMetal"
  homepage "https://github.com/Epistates/pmetal"

  zap trash: [
    "~/Library/Application Support/ai.pmetal.desktop",
  ]
end
'''

SAMPLE_SUMS = "\n".join([
    f"{NEW_CLI_SHA}  ./pmetal-v0.12.0-aarch64-apple-darwin.tar.gz",
    f"{NEW_DMG_SHA}  ./PMetal-v0.12.0-aarch64-apple-darwin-PMetal.dmg",
    f"{WHEEL_SHA}  ./pmetal-0.12.0-cp311-abi3-macosx_14_0_arm64.whl",
    f"{METALLIB_SHA}  ./mlx.metallib",
]) + "\n"


class UpdateHomebrewTapTests(unittest.TestCase):
    def make_tap(self, tmp: str, formula: str = FORMULA_TEMPLATE, cask: str = CASK_TEMPLATE) -> Path:
        root = Path(tmp)
        (root / "Formula").mkdir()
        (root / "Casks").mkdir()
        (root / "Formula" / "pmetal.rb").write_text(formula, encoding="utf-8")
        (root / "Casks" / "pmetal.rb").write_text(cask, encoding="utf-8")
        return root

    def run_script(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_updates_from_checksums_strips_leading_v_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tap = self.make_tap(tmp)
            sums = tap / "SHA256SUMS"
            sums.write_text(SAMPLE_SUMS, encoding="utf-8")

            first = self.run_script("--version", "v0.12.0", "--checksums", str(sums), "--tap-dir", str(tap))
            self.assertEqual(first.returncode, 0, first.stderr)

            formula = (tap / "Formula" / "pmetal.rb").read_text(encoding="utf-8")
            cask = (tap / "Casks" / "pmetal.rb").read_text(encoding="utf-8")

            self.assertIn(
                'url "https://github.com/Epistates/pmetal/releases/download/v0.12.0/pmetal-v0.12.0-aarch64-apple-darwin.tar.gz"',
                formula,
            )
            self.assertIn(f'sha256 "{NEW_CLI_SHA}"', formula)
            self.assertIn("Keep this untouched.", formula)

            self.assertIn('version "0.12.0"', cask)
            self.assertIn(f'sha256 "{NEW_DMG_SHA}"', cask)
            self.assertIn('"~/Library/Application Support/ai.pmetal.desktop"', cask)
            self.assertIn('#{version}', cask)

            second = self.run_script("--version", "0.12.0", "--checksums", str(sums), "--tap-dir", str(tap))
            self.assertEqual(second.returncode, 0, second.stderr)
            self.assertEqual((tap / "Formula" / "pmetal.rb").read_text(encoding="utf-8"), formula)
            self.assertEqual((tap / "Casks" / "pmetal.rb").read_text(encoding="utf-8"), cask)

    def test_rejects_missing_assets_and_ambiguous_checksums(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tap = self.make_tap(tmp)
            missing_cli = tap / "missing_cli.sums"
            missing_cli.write_text(f"{NEW_DMG_SHA}  PMetal-v0.12.0-aarch64-apple-darwin-PMetal.dmg\n", encoding="utf-8")
            res = self.run_script("--version", "0.12.0", "--checksums", str(missing_cli), "--tap-dir", str(tap))
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("pmetal-v0.12.0-aarch64-apple-darwin.tar.gz", res.stderr)

            missing_dmg = tap / "missing_dmg.sums"
            missing_dmg.write_text(f"{NEW_CLI_SHA}  pmetal-v0.12.0-aarch64-apple-darwin.tar.gz\n", encoding="utf-8")
            res = self.run_script("--version", "0.12.0", "--checksums", str(missing_dmg), "--tap-dir", str(tap))
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("PMetal-v0.12.0-aarch64-apple-darwin-PMetal.dmg", res.stderr)

            dup = tap / "dup.sums"
            dup.write_text(SAMPLE_SUMS + f"{NEW_CLI_SHA}  pmetal-v0.12.0-aarch64-apple-darwin.tar.gz\n", encoding="utf-8")
            res = self.run_script("--version", "0.12.0", "--checksums", str(dup), "--tap-dir", str(tap))
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("ambiguous", res.stderr)

    def test_rejects_invalid_sha_and_malformed_formula_without_partial_writes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tap = self.make_tap(tmp)
            res = self.run_script(
                "--version", "0.12.0",
                "--cli-sha256", "not-a-sha",
                "--dmg-sha256", NEW_DMG_SHA,
                "--tap-dir", str(tap),
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("invalid sha256", res.stderr)

            res = self.run_script(
                "--version", "0.12.0",
                "--cli-sha256", NEW_CLI_SHA.replace("1", "A"),
                "--dmg-sha256", NEW_DMG_SHA,
                "--tap-dir", str(tap),
            )
            self.assertNotEqual(res.returncode, 0)

        with tempfile.TemporaryDirectory() as tmp:
            bad_cask = 'cask "pmetal" do\n  name "PMetal"\nend\n'
            tap = self.make_tap(tmp, cask=bad_cask)
            res = self.run_script(
                "--version", "0.12.0",
                "--cli-sha256", NEW_CLI_SHA,
                "--dmg-sha256", NEW_DMG_SHA,
                "--tap-dir", str(tap),
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("cask version", res.stderr)
            self.assertEqual((tap / "Formula" / "pmetal.rb").read_text(encoding="utf-8"), FORMULA_TEMPLATE)
