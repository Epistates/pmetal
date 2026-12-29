"""Offline unit tests for scripts/sign_wheel.py."""

from __future__ import annotations

import csv
import io
import stat
import tempfile
import unittest
import zipfile
from pathlib import Path

from sign_wheel import (
    find_record_member,
    is_macho_header,
    pep427_hash,
    signing_sort_key,
    verify_record,
)


def _write_test_wheel(path: Path, files: dict[str, tuple[bytes, int]]) -> str:
    record_name = "pmetal-0.11.0.dist-info/RECORD"
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, (data, mode) in files.items():
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = (stat.S_IFREG | mode) << 16
            zf.writestr(info, data)
            digest, size = pep427_hash(data)
            writer.writerow([name, digest, size])
        writer.writerow([record_name, "", ""])
        info = zipfile.ZipInfo(record_name, date_time=(1980, 1, 1, 0, 0, 0))
        info.external_attr = (stat.S_IFREG | 0o644) << 16
        zf.writestr(info, buf.getvalue().encode("utf-8"))
    return record_name


class SignWheelTests(unittest.TestCase):
    def test_macho_magic_detection_skips_metallib_and_python(self) -> None:
        self.assertTrue(is_macho_header(b"\xcf\xfa\xed\xfe\x0c\x00\x00\x01"))
        self.assertTrue(is_macho_header(b"\xca\xfe\xba\xbe\x00\x00\x00\x02"))
        self.assertTrue(is_macho_header(b"\xce\xfa\xed\xfe\x00\x00\x00\x00"))
        self.assertFalse(is_macho_header(b"MTLB\x01\x02\x03\x04"))
        self.assertFalse(is_macho_header(b"def main(): pass"))
        self.assertFalse(is_macho_header(b"\xcf\xfa"))

    def test_inside_out_signing_order(self) -> None:
        members = [
            "pmetal/_bin/pmetal",
            "pmetal/pmetal.abi3.so",
            "pmetal/_bin/libpmetal_mlx.dylib",
            "pmetal/_bin/helper.dylib",
        ]
        ordered = sorted(members, key=signing_sort_key)
        self.assertEqual(
            ordered,
            [
                "pmetal/_bin/helper.dylib",
                "pmetal/_bin/libpmetal_mlx.dylib",
                "pmetal/pmetal.abi3.so",
                "pmetal/_bin/pmetal",
            ],
        )

    def test_pep427_hash_is_unpadded_urlsafe_sha256(self) -> None:
        digest, size = pep427_hash(b"hello world")
        self.assertTrue(digest.startswith("sha256="))
        self.assertNotIn("=", digest[len("sha256=") :])
        self.assertNotIn("+", digest)
        self.assertNotIn("/", digest)
        self.assertEqual(size, "11")

    def test_verify_record_passes_and_catches_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            whl = Path(tmp) / "pmetal-0.11.0-cp311-abi3-macosx_14_0_arm64.whl"
            rec_name = _write_test_wheel(
                whl,
                {
                    "pmetal/__init__.py": (b"VALUE = 1\n", 0o644),
                    "pmetal/_bin/mlx.metallib": (b"MTLB" + b"\x00" * 16, 0o644),
                    "pmetal/_bin/pmetal": (b"not-a-macho", 0o755),
                },
            )
            with zipfile.ZipFile(whl, "r") as zf:
                found = find_record_member(zf.namelist())
                self.assertEqual(found, rec_name)
                self.assertEqual(verify_record(zf, found), [])

            tampered = Path(tmp) / "tampered.whl"
            with (
                zipfile.ZipFile(whl, "r") as src,
                zipfile.ZipFile(tampered, "w", compression=zipfile.ZIP_DEFLATED) as dst,
            ):
                for info in src.infolist():
                    data = src.read(info.filename)
                    if info.filename == "pmetal/__init__.py":
                        data = b"VALUE = 2\n"
                    dst.writestr(info, data)
            with zipfile.ZipFile(tampered, "r") as zf:
                errors = verify_record(zf, rec_name)
            self.assertEqual(len(errors), 1)
            self.assertIn("pmetal/__init__.py", errors[0])


if __name__ == "__main__":
    unittest.main()
