#!/usr/bin/env python3
"""Update Epistates/homebrew-tap Formula/pmetal.rb and Casks/pmetal.rb for a release."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

VERSION_RE = re.compile(r"^\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
CHECKSUM_LINE_RE = re.compile(r"^([0-9a-f]{64})\s+\*?(?:\./)?(.+)$")

FORMULA_URL_RE = re.compile(
    r'^(?P<prefix>\s*url\s+")'
    r"https://github\.com/[Ee]pistates/pmetal/releases/download/"
    r"v[^/]+/pmetal-v[^/]+-aarch64-apple-darwin\.tar\.gz"
    r'(?P<suffix>"\s*)$',
    re.MULTILINE,
)
FORMULA_SHA_RE = re.compile(
    r'^(?P<prefix>\s*sha256\s+")[0-9a-fA-F]{64}(?P<suffix>"\s*)$',
    re.MULTILINE,
)
CASK_VERSION_RE = re.compile(
    r'^(?P<prefix>\s*version\s+")[^"]+(?P<suffix>"\s*)$',
    re.MULTILINE,
)
CASK_SHA_RE = re.compile(
    r'^(?P<prefix>\s*sha256\s+")[0-9a-fA-F]{64}(?P<suffix>"\s*)$',
    re.MULTILINE,
)


def normalize_version(raw: str) -> str:
    version = raw[1:] if raw.startswith("v") else raw
    if not VERSION_RE.match(version):
        raise ValueError(f"invalid release version: {raw!r}")
    return version


def validate_sha256(name: str, digest: str) -> str:
    if not SHA256_RE.match(digest):
        raise ValueError(f"invalid sha256 for {name}: {digest!r} (expected 64 lowercase hex chars)")
    return digest


def parse_checksums(text: str, version: str) -> tuple[str, str]:
    cli_asset = f"pmetal-v{version}-aarch64-apple-darwin.tar.gz"
    dmg_asset = f"PMetal-v{version}-aarch64-apple-darwin-PMetal.dmg"
    found: dict[str, list[str]] = {cli_asset: [], dmg_asset: []}

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        match = CHECKSUM_LINE_RE.match(line)
        if not match:
            raise ValueError(f"invalid SHA256SUMS line {lineno}: {raw_line!r}")
        digest, asset = match.group(1), match.group(2)
        if asset in found:
            found[asset].append(digest)

    for asset in (cli_asset, dmg_asset):
        matches = found[asset]
        if len(matches) == 0:
            raise ValueError(f"missing checksum for {asset} in SHA256SUMS")
        if len(matches) > 1:
            raise ValueError(f"ambiguous checksums for {asset} in SHA256SUMS ({len(matches)} entries)")

    return found[cli_asset][0], found[dmg_asset][0]


def replace_exactly_once(content: str, pattern: re.Pattern[str], replacement: str, label: str, path: Path) -> str:
    updated, count = pattern.subn(replacement, content)
    if count != 1:
        raise ValueError(f"expected exactly 1 {label} line in {path}, found {count}")
    return updated


def render_formula(content: str, version: str, cli_sha256: str, path: Path) -> str:
    cli_url = (
        f"https://github.com/Epistates/pmetal/releases/download/"
        f"v{version}/pmetal-v{version}-aarch64-apple-darwin.tar.gz"
    )
    updated = replace_exactly_once(
        content,
        FORMULA_URL_RE,
        rf"\g<prefix>{cli_url}\g<suffix>",
        "formula url",
        path,
    )
    return replace_exactly_once(
        updated,
        FORMULA_SHA_RE,
        rf"\g<prefix>{cli_sha256}\g<suffix>",
        "formula sha256",
        path,
    )


def render_cask(content: str, version: str, dmg_sha256: str, path: Path) -> str:
    updated = replace_exactly_once(
        content,
        CASK_VERSION_RE,
        rf"\g<prefix>{version}\g<suffix>",
        "cask version",
        path,
    )
    return replace_exactly_once(
        updated,
        CASK_SHA_RE,
        rf"\g<prefix>{dmg_sha256}\g<suffix>",
        "cask sha256",
        path,
    )


def update_tap(tap_dir: Path, version: str, cli_sha256: str, dmg_sha256: str) -> None:
    formula_path = tap_dir / "Formula" / "pmetal.rb"
    cask_path = tap_dir / "Casks" / "pmetal.rb"

    formula_original = formula_path.read_text(encoding="utf-8")
    cask_original = cask_path.read_text(encoding="utf-8")

    formula_updated = render_formula(formula_original, version, cli_sha256, formula_path)
    cask_updated = render_cask(cask_original, version, dmg_sha256, cask_path)

    if formula_updated != formula_original:
        formula_path.write_text(formula_updated, encoding="utf-8")
    if cask_updated != cask_original:
        cask_path.write_text(cask_updated, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="Release version (optional leading 'v')")
    parser.add_argument("--tap-dir", required=True, type=Path, help="Path to Epistates/homebrew-tap checkout")
    parser.add_argument("--checksums", type=Path, help="Path to release SHA256SUMS file")
    parser.add_argument("--cli-sha256", help="SHA-256 digest of the CLI tarball")
    parser.add_argument("--dmg-sha256", help="SHA-256 digest of the GUI DMG")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        version = normalize_version(args.version)
        if args.checksums is not None:
            parsed_cli, parsed_dmg = parse_checksums(args.checksums.read_text(encoding="utf-8"), version)
            cli_sha256 = validate_sha256("CLI tarball", args.cli_sha256 or parsed_cli)
            dmg_sha256 = validate_sha256("GUI DMG", args.dmg_sha256 or parsed_dmg)
        else:
            if not args.cli_sha256 or not args.dmg_sha256:
                raise ValueError("provide --checksums or both --cli-sha256 and --dmg-sha256")
            cli_sha256 = validate_sha256("CLI tarball", args.cli_sha256)
            dmg_sha256 = validate_sha256("GUI DMG", args.dmg_sha256)
        update_tap(args.tap_dir, version, cli_sha256, dmg_sha256)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
