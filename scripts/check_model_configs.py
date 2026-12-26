"""Run the released configuration matrix without downloading model weights."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def stage(directory, caches, offline):
    manifest = {}
    sources = {}
    with (ROOT / "docs/audits/model-configs.csv").open(newline="") as table:
        for row in csv.DictReader(table):
            repo, revision, scope = row["repository"], row["revision"], row["scope"]
            if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or ".." in repo:
                raise ValueError(repo)
            if not re.fullmatch("[0-9a-f]{40}", revision) or scope not in ("root", "text_config"):
                raise ValueError(row)
            key = (repo, revision)
            if key not in sources:
                package = "models--" + repo.replace("/", "--")
                for cache in caches:
                    path = cache / package / "snapshots" / revision / "config.json"
                    if path.is_file():
                        sources[key] = path.read_bytes()
                        break
                else:
                    if offline:
                        raise FileNotFoundError(f"Missing cached config {repo}@{revision}")
                    url = f"https://huggingface.co/{repo}/raw/{revision}/config.json"
                    with urlopen(url, timeout=30) as response:
                        sources[key] = response.read()
            data = sources[key]
            if scope == "text_config":
                data = json.dumps(json.loads(data)["text_config"]).encode()
            if hashlib.sha256(data).hexdigest() != row["config_sha256"]:
                raise ValueError(f"Digest mismatch for {repo}@{revision} ({scope})")
            slug = repo.replace("/", "__") + ("-text" if scope == "text_config" else "")
            target = directory / slug
            target.mkdir()
            (target / "config.json").write_bytes(data)
            manifest[slug] = row["expected_dispatch"]
    (directory / "_manifest.json").write_text(json.dumps(manifest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, action="append", default=[], help="HF hub cache root")
    parser.add_argument("--offline", action="store_true", help="Require every config in a local cache")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="pmetal-configs-") as tmp:
        stage(Path(tmp), args.cache, args.offline)
        subprocess.run([
            "cargo", "test", "--locked", "--profile", "ci", "-p", "pmetal-models",
            *(["--offline"] if args.offline else []), "--test", "integration", "--",
            "real_config_parity::", "architecture_resolution::", "--include-ignored",
            "--test-threads=1", "--nocapture",
        ], cwd=ROOT, env={**os.environ, "PMETAL_REAL_CONFIGS": tmp}, check=True)


if __name__ == "__main__":
    main()
