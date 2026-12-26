"""Exercise the release archive and checksum contract without network access."""

import hashlib
import io
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
TAG = 'v0.10.0'
ASSET = f'pmetal-{TAG}-aarch64-apple-darwin.tar.gz'
RELEASES = 'https://github.com/epistates/pmetal/releases'
PIN = f'{RELEASES}/download/{TAG}'


class Installer(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.prefix = self.root / 'user space'
        for name, body in {
            'uname': 'case "$1" in -s) echo Darwin;; -m) echo arm64;; esac',
            'curl': """
while [ "$1" != "-o" ]; do url=$1; shift; done
echo "$url" >> "$FIXTURE/requests"
cp "$FIXTURE/${url##*/}" "$2"
""",
        }.items():
            script = self.root / name
            script.write_text('#!/bin/sh\nset -eu\n' + body + '\n')
            script.chmod(0o755)
        self.archive = self.root / ASSET
        with tarfile.open(self.archive, 'w:gz') as tar:
            for name in ['pmetal', 'mlx.metallib']:
                data = name.encode()
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        sha = hashlib.sha256(self.archive.read_bytes()).hexdigest()
        self.line = f'{sha}  ./{ASSET}\n'
        self.sums = self.root / 'SHA256SUMS'
        self.sums.write_text(f'{sha}  ./PMetal-desktop.tar.gz\n' + self.line)

    def install(self, *args):
        env = dict(os.environ, FIXTURE=str(self.root), PATH=f"{self.root}:{os.environ['PATH']}")
        return subprocess.run(
            ['sh', ROOT / 'packaging/install.sh', '--prefix', self.prefix, *args],
            env=env, capture_output=True, text=True,
        )

    def test_latest_resolves_once_and_pins_download(self):
        result = self.install()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.root / 'requests').read_text().splitlines(), [
            f'{RELEASES}/latest/download/SHA256SUMS', f'{PIN}/{ASSET}',
        ])
        for name in ['pmetal', 'mlx.metallib']:
            self.assertEqual((self.prefix / 'bin' / name).read_text(), name)
        self.assertTrue(os.access(self.prefix / 'bin/pmetal', os.X_OK))
        formula = (ROOT / 'packaging/homebrew/pmetal.rb.in').read_text()
        self.assertIn(f'url "{PIN}/{ASSET}"', formula.replace('__VERSION__', TAG[1:]))

    def test_pinned_install_and_bad_update(self):
        self.sums.write_text(self.line.replace('./', ''))
        result = self.install('--version', TAG)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.root / 'requests').read_text().splitlines()[0], f'{PIN}/SHA256SUMS')
        self.archive.write_bytes(b'corrupt')
        self.assertIn('SHA-256 mismatch', self.install('--version', TAG).stderr)
        self.assertEqual((self.prefix / 'bin/pmetal').read_text(), 'pmetal')

    def test_wrong_version_or_ambiguous_manifest_stops_before_download(self):
        self.assertNotEqual(self.install('--version', 'v0.9.2').returncode, 0)
        self.sums.write_text(self.line * 2)
        self.assertNotEqual(self.install().returncode, 0)
        self.assertNotIn(ASSET, (self.root / 'requests').read_text())
        self.assertFalse(self.prefix.exists())
