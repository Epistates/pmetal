#!/usr/bin/env python3
"""Compare direct dependency resolutions across PMetal's independent workspaces."""

from collections import defaultdict
from pathlib import Path
import json
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
WORKSPACES = (Path("."), Path("crates/pmetal-ffi"), Path("crates/pmetal-gui/src-tauri"), Path("fuzz"))


def declarations(manifest):
    """Read inline, dotted and table syntax, including target-specific edges."""
    for group in (manifest, *manifest.get("target", {}).values()):
        for section in ("dependencies", "build-dependencies", "dev-dependencies"):
            for name, value in group.get(section, {}).items():
                yield section, name, {"version": value} if isinstance(value, str) else value


def check_manifests(root):
    metadata = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"], cwd=root,
    ))
    members = {Path(p["manifest_path"]).resolve().parent: p["name"]
               for p in metadata["packages"] if p["id"] in metadata["workspace_members"]}
    shared = tomllib.loads((root / "Cargo.toml").read_text())["workspace"]["dependencies"]
    used = set()
    errors = []
    for directory in members:
        manifest = directory / "Cargo.toml"
        for section, name, dep in declarations(tomllib.loads(manifest.read_text())):
            # Unversioned local dev edges are stripped during publishing.
            if (section == "dev-dependencies" and "path" in dep
                    and dep.keys() <= {"path", "features", "default-features"}
                    and members.get((directory / dep["path"]).resolve()) == name):
                continue
            if (dep.get("workspace") is not True
                    or dep.keys() - {"workspace", "features", "optional", "default-features", "public"}):
                errors.append(f"{manifest.relative_to(root)} [{section}] {name} must inherit "
                              "its requirement and source from [workspace.dependencies]")
            else:
                used.add(name)
    for name in sorted(shared.keys() - used):
        errors.append(f"Cargo.toml [workspace.dependencies] {name} has no users")

    # Independent workspaces repeat registry requirements. Compare by package
    # name so a local rename cannot hide a different requirement.
    requirements = {}
    for workspace in WORKSPACES:
        path = workspace / "Cargo.toml"
        manifest = tomllib.loads((root / path).read_text())
        if workspace == WORKSPACES[0]:
            manifest = manifest["workspace"]
        for _, name, dep in declarations(manifest):
            if "path" in dep:
                continue
            package = dep.get("package", name) if name != "tokenizers-legacy" else name
            requirement = dep.get("version")
            previous, owner = requirements.setdefault(package, (requirement, path))
            if previous != requirement:
                errors.append(f"{path} requires {package} {requirement}, {owner} requires {previous}")
    return errors


def direct_edges(packages):
    """Cargo omits version and source when the name alone is unique."""
    by_name = defaultdict(list)
    for package in packages:
        by_name[package["name"]].append(package)
    for owner in packages:
        if "source" in owner:
            continue
        for edge in owner.get("dependencies", []):
            name, *qualifiers = edge.split(maxsplit=2)
            candidates = by_name[name]
            if qualifiers:
                candidates = [p for p in candidates if p["version"] == qualifiers[0]]
            if len(qualifiers) == 2:
                candidates = [p for p in candidates if f"({p.get('source')})" == qualifiers[1]]
            if len(candidates) != 1:
                raise ValueError(f"{owner['name']} has an ambiguous or missing lock entry for {edge}")
            package = candidates[0]
            # The legacy GGUF/offset adapter intentionally uses tokenizers 0.23.
            if name == "tokenizers" and package["version"].startswith("0.23."):
                name = "tokenizers-legacy"
            yield name, (package["version"], package.get("source", "path")), owner["name"]


def check(root):
    resolved = defaultdict(lambda: defaultdict(set))
    errors = []
    profiles = {}
    for workspace in WORKSPACES:
        lock = workspace / "Cargo.lock"
        with (root / lock).open("rb") as f:
            packages = tomllib.load(f)["package"]
        for name, identity, owner in direct_edges(packages):
            resolved[name][identity].add(f"{lock} ({owner})")
        with (root / workspace / "Cargo.toml").open("rb") as f:
            profiles[workspace] = tomllib.load(f).get("profile", {})

    for name, versions in sorted(resolved.items()):
        if len(versions) > 1:
            details = [
                f"{version} from {source} in {', '.join(sorted(owners))}"
                for (version, source), owners in sorted(versions.items())
            ]
            errors.append(f"{name} resolves inconsistently: " + " / ".join(details))

    # Different profile settings change Cargo fingerprints in the shared target.
    for profile in ("dev", "ci"):
        for workspace in WORKSPACES[1:]:
            if profiles[WORKSPACES[0]][profile] != profiles[workspace].get(profile):
                errors.append(f"{workspace} and root [profile.{profile}] settings differ")
    return errors, len(resolved)


if __name__ == "__main__":
    errors, count = check(ROOT)
    errors.extend(check_manifests(ROOT))
    for error in errors:
        print(f"FAIL: {error}", file=sys.stderr)
    if errors:
        sys.exit(1)
    print(f"{count} direct dependency names agree across all four Cargo lockfiles")
