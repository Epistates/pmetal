import fcntl
import os
from pathlib import Path
import tempfile
import unittest

from prune_target import prune


class PruneTarget(unittest.TestCase):
    def test_variants_locks_and_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)
            profile = target / "ci"
            package = profile / "build" / "serde"
            old = package / ("1" * 16)
            fresh = package / ("2" * 16)
            for unit in (old, fresh):
                (unit / "fingerprint").mkdir(parents=True)
            prefix = target / "mlx-prefix"
            prefix.mkdir()
            (package / ("3" * 16)).symlink_to(prefix)
            lock = profile / ".cargo-lock"
            lock.touch()
            for path in target.rglob("*"):
                os.utime(path, (1, 1), follow_symlinks=False)
            (fresh / "fingerprint" / "lib-serde").touch()
            prune(target, 2)
            self.assertTrue(old.exists())
            with lock.open("r+b") as handle:
                fcntl.flock(handle, fcntl.LOCK_EX)
                prune(target, 2, apply=True)
                self.assertTrue(old.exists())
            prune(target, 2, apply=True)
            self.assertFalse(old.exists())
            self.assertTrue(fresh.exists())
            self.assertTrue(prefix.exists())
            self.assertTrue((package / ("3" * 16)).is_symlink())
