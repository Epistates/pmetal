"""Preview or prune stale Cargo build units without removing entire crate trees."""

import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path
import re
import shutil
import time


def directories(parent):
    if not parent.is_symlink() and parent.is_dir():
        for path in parent.iterdir():
            if not path.is_symlink() and path.is_dir():
                yield path


def units(profile):
    # Cargo 1.101 groups units under the package name. The parent mtime
    # doesn't change when an existing variant is recompiled.
    for package in directories(profile / "build"):
        if re.fullmatch(r".+-[0-9a-f]{16}", package.name):
            yield package  # older Cargo, one hash per build directory
        else:
            for unit in directories(package):
                if re.fullmatch("[0-9a-f]{16}", unit.name) and (unit / "fingerprint").is_dir():
                    yield unit
    for name in ("deps", ".fingerprint", "incremental"):
        folder = profile / name
        if not folder.is_symlink() and folder.is_dir():
            for path in folder.iterdir():
                if not path.is_symlink():
                    yield path


def stale(path, cutoff):
    # Include regenerated outputs, even when the unit directory is old.
    if path.lstat().st_mtime >= cutoff:
        return False
    return path.is_symlink() or not path.is_dir() or all(
        stale(child, cutoff) for child in path.iterdir()
    )


def prune(target, cutoff, apply=False):
    for profile in directories(target):
        lock = profile / ".cargo-lock"
        if profile.name == "mlx-prefix" or not lock.is_file():
            continue
        with ExitStack() as stack:
            if apply:
                try:
                    for path in (lock, profile / ".cargo-build-lock"):
                        if path.exists():
                            handle = stack.enter_context(path.open("r+b"))
                            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    print(f"Skipping busy Cargo profile {profile}")
                    continue
            for unit in units(profile):
                if stale(unit, cutoff):
                    print("Removing" if apply else "Would remove", unit)
                    if apply:
                        if unit.is_dir():
                            shutil.rmtree(unit)
                        else:
                            unit.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("days", type=int, nargs="?", default=3)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if args.days < 1:
        parser.error("days must be positive")
    prune(Path(__file__).resolve().parents[1] / "target", time.time() - args.days * 86400, args.apply)
