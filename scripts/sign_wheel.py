#!/usr/bin/env python3
"""Sign or verify Mach-O binaries inside a Python wheel (PEP 427).

Signs inside-out without `--deep`: `.dylib` libraries first, then `.so`
extension modules, then other Mach-O executables (such as `_bin/pmetal`).
Non-Mach-O files (including `mlx.metallib` data archives and `.py` sources)
are never passed to `codesign`. After signing, `*.dist-info/RECORD` is
recomputed with unpadded URL-safe base64 SHA-256 digests and byte sizes while
preserving POSIX permissions (`external_attr`).
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import os
import stat
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

MACHO_MAGICS = frozenset(
    {
        b"\xcf\xfa\xed\xfe",  # MH_MAGIC_64 (little-endian)
        b"\xfe\xed\xfa\xcf",  # MH_CIGAM_64 (big-endian)
        b"\xca\xfe\xba\xbe",  # FAT_MAGIC
        b"\xbe\xba\xfe\xca",  # FAT_CIGAM
        b"\xce\xfa\xed\xfe",  # MH_MAGIC (32-bit little-endian)
        b"\xfe\xed\xfa\xce",  # MH_CIGAM (32-bit big-endian)
    }
)


def is_macho_header(head: bytes) -> bool:
    """Return True if the leading bytes start with a Mach-O or fat binary magic."""
    return len(head) >= 4 and head[:4] in MACHO_MAGICS


def is_macho_file(path: Path) -> bool:
    """Return True if `path` is a regular file with a Mach-O header."""
    if not path.is_file() or path.is_symlink():
        return False
    with path.open("rb") as f:
        return is_macho_header(f.read(4))


def signing_sort_key(arcname: str) -> tuple[int, str]:
    """Order Mach-O members inside-out: dylibs, then .so extensions, then executables."""
    lower = arcname.lower()
    if lower.endswith(".dylib"):
        rank = 0
    elif lower.endswith(".so"):
        rank = 1
    else:
        rank = 2
    return (rank, arcname)


def pep427_hash(data: bytes) -> tuple[str, str]:
    """Return `(sha256=<urlsafe-b64-no-pad>, <byte-len>)` per PEP 427."""
    digest = hashlib.sha256(data).digest()
    encoded = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"sha256={encoded}", str(len(data))


def find_record_member(names: list[str]) -> str:
    """Locate the single `*.dist-info/RECORD` member in a wheel archive."""
    matches = [
        name
        for name in names
        if name.endswith(".dist-info/RECORD") and name.count("/") == 1
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one *.dist-info/RECORD in wheel, found {matches}"
        )
    return matches[0]


def verify_record(zf: zipfile.ZipFile, record_name: str) -> list[str]:
    """Validate every member's SHA-256 digest and size against `RECORD`."""
    errors: list[str] = []
    raw_record = zf.read(record_name).decode("utf-8")
    seen: set[str] = set()
    reader = csv.reader(io.StringIO(raw_record, newline=""))
    for row in reader:
        if not row:
            continue
        if len(row) != 3:
            errors.append(f"Malformed RECORD row: {row!r}")
            continue
        member, digest, size = row
        seen.add(member)
        if member == record_name:
            if digest != "" or size != "":
                errors.append(f"RECORD self-entry must have empty hash/size: {row!r}")
            continue
        try:
            data = zf.read(member)
        except KeyError:
            errors.append(f"RECORD references missing member: {member}")
            continue
        exp_digest, exp_size = pep427_hash(data)
        if digest != exp_digest or size != exp_size:
            errors.append(
                f"RECORD mismatch for {member}: got ({digest}, {size}), "
                f"expected ({exp_digest}, {exp_size})"
            )
    archive_members = {info.filename for info in zf.infolist() if not info.is_dir()}
    unlisted = sorted(archive_members - seen)
    if unlisted:
        errors.append(f"Archive members missing from RECORD: {unlisted}")
    return errors


def _extract_preserving_mode(
    zf: zipfile.ZipFile, info: zipfile.ZipInfo, dest: Path
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zf.open(info, "r") as src, dest.open("wb") as dst:
        dst.write(src.read())
    mode = (info.external_attr >> 16) & 0o7777
    if mode:
        os.chmod(dest, mode)


def _run_codesign(cmd: list[str], target: Path) -> None:
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(f"codesign failed for {target}: {detail}")


def verify_wheel(wheel_path: Path) -> None:
    """Verify PEP 427 `RECORD` digests and strict `codesign` validity of Mach-O members."""
    with tempfile.TemporaryDirectory(prefix="pmetal-wheel-verify-") as tmp:
        tmp_root = Path(tmp)
        with zipfile.ZipFile(wheel_path, "r") as zf:
            record_name = find_record_member(zf.namelist())
            errors = verify_record(zf, record_name)
            if errors:
                raise RuntimeError("\n".join(errors))
            machos: list[tuple[str, Path]] = []
            for info in zf.infolist():
                if info.is_dir():
                    continue
                with zf.open(info, "r") as f:
                    if not is_macho_header(f.read(4)):
                        continue
                out_path = tmp_root / info.filename
                _extract_preserving_mode(zf, info, out_path)
                machos.append((info.filename, out_path))
        for arcname, path in sorted(machos, key=lambda item: signing_sort_key(item[0])):
            _run_codesign(["codesign", "--verify", "--strict", str(path)], Path(arcname))
    print(f"Verified RECORD and {len(machos)} Mach-O binary(s) in {wheel_path.name}")


def sign_wheel(wheel_path: Path, identity: str | None) -> None:
    """Sign all Mach-O binaries inside `wheel_path` inside-out and refresh `RECORD`."""
    wheel_path = wheel_path.resolve()
    with tempfile.TemporaryDirectory(prefix="pmetal-wheel-sign-") as tmp:
        tmp_root = Path(tmp)
        members: list[tuple[zipfile.ZipInfo, Path]] = []
        machos: list[tuple[str, Path]] = []
        with zipfile.ZipFile(wheel_path, "r") as zf:
            record_name = find_record_member(zf.namelist())
            for info in zf.infolist():
                if info.is_dir():
                    continue
                out_path = tmp_root / info.filename
                _extract_preserving_mode(zf, info, out_path)
                members.append((info, out_path))
                if info.filename != record_name and is_macho_file(out_path):
                    machos.append((info.filename, out_path))

        machos.sort(key=lambda item: signing_sort_key(item[0]))
        for arcname, path in machos:
            if identity:
                cmd = [
                    "codesign",
                    "--force",
                    "--verify",
                    "--timestamp",
                    "--options",
                    "runtime",
                    "--sign",
                    identity,
                    str(path),
                ]
            else:
                cmd = ["codesign", "--force", "--sign", "-", str(path)]
            _run_codesign(cmd, Path(arcname))
            _run_codesign(["codesign", "--verify", "--strict", str(path)], Path(arcname))

        record_buf = io.StringIO(newline="")
        writer = csv.writer(record_buf, lineterminator="\n")
        member_data: dict[str, bytes] = {}
        for info, path in members:
            if info.filename == record_name:
                continue
            data = path.read_bytes()
            member_data[info.filename] = data
            digest, size = pep427_hash(data)
            writer.writerow([info.filename, digest, size])
        writer.writerow([record_name, "", ""])
        member_data[record_name] = record_buf.getvalue().encode("utf-8")

        fd, tmp_zip_name = tempfile.mkstemp(
            prefix=".sign-wheel-", suffix=".whl", dir=str(wheel_path.parent)
        )
        os.close(fd)
        tmp_zip = Path(tmp_zip_name)
        try:
            with zipfile.ZipFile(
                tmp_zip, "w", compression=zipfile.ZIP_DEFLATED
            ) as out_zf:
                for orig_info, _ in members:
                    new_info = zipfile.ZipInfo(
                        filename=orig_info.filename, date_time=orig_info.date_time
                    )
                    new_info.compress_type = zipfile.ZIP_DEFLATED
                    new_info.create_system = orig_info.create_system
                    ext = orig_info.external_attr
                    if not (ext >> 16):
                        ext = (stat.S_IFREG | 0o644) << 16
                    new_info.external_attr = ext
                    out_zf.writestr(new_info, member_data[orig_info.filename])
            os.replace(tmp_zip, wheel_path)
        except Exception:
            tmp_zip.unlink(missing_ok=True)
            raise
    mode_label = f"Developer ID ({identity})" if identity else "ad-hoc"
    print(f"Signed {len(machos)} Mach-O binary(s) ({mode_label}) in {wheel_path.name}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", required=True, type=Path, help="Path to .whl file")
    parser.add_argument(
        "--identity",
        default=None,
        help="Apple codesign identity (omit for ad-hoc signing)",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify RECORD digests and Mach-O signatures",
    )
    args = parser.parse_args(argv)
    if not args.wheel.is_file():
        print(f"ERROR: wheel not found: {args.wheel}", file=sys.stderr)
        return 1
    if args.verify_only:
        verify_wheel(args.wheel)
    else:
        sign_wheel(args.wheel, args.identity)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
