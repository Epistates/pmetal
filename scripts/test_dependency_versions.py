"""Offline regression checks for Cargo.lock and profile consistency."""

import tempfile
import tomllib
import unittest
from pathlib import Path

from check_dependency_versions import WORKSPACES, check, declarations, direct_edges


class DependencyVersions(unittest.TestCase):
    def test_target_and_table_declarations(self):
        manifest = tomllib.loads("""
            [dependencies]
            ordinary.workspace = true
            [build-dependencies.generator]
            workspace = true
            [target.'cfg(target_os = "macos")'.dev-dependencies]
            renamed = { package = "library", version = "2" }
        """)
        self.assertEqual(list(declarations(manifest)), [
            ("dependencies", "ordinary", {"workspace": True}),
            ("build-dependencies", "generator", {"workspace": True}),
            ("dev-dependencies", "renamed", {"package": "library", "version": "2"}),
        ])

    def test_same_version_from_different_sources(self):
        packages = [
            {"name": "local", "dependencies": ["dep 1.0.0 (git+example#abc)"]},
            {"name": "dep", "version": "1.0.0", "source": "registry"},
            {"name": "dep", "version": "1.0.0", "source": "git+example#abc"},
        ]
        self.assertEqual(list(direct_edges(packages)), [
            ("dep", ("1.0.0", "git+example#abc"), "local"),
        ])
        packages[0]["dependencies"] = ["dep 1.0.0"]
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            list(direct_edges(packages))

    def test_distinguishes_legacy_adapter_and_transitive_dependencies(self):
        packages = [
            {"name": "pmetal-data", "dependencies": ["tokenizers 1.0.1", "tokenizers 0.23.2"]},
            {"name": "tokenizers", "version": "1.0.1", "source": "registry", "dependencies": ["syn"]},
            {"name": "tokenizers", "version": "0.23.2", "source": "registry"},
            {"name": "syn", "version": "2.0.0", "source": "registry"},
        ]
        self.assertEqual(
            list(direct_edges(packages)),
            [
                ("tokenizers", ("1.0.1", "registry"), "pmetal-data"),
                ("tokenizers-legacy", ("0.23.2", "registry"), "pmetal-data"),
            ],
        )

    def test_detects_patch_drift_and_profile_divergence(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for workspace in WORKSPACES:
                directory = root / workspace
                directory.mkdir(parents=True, exist_ok=True)
                (directory / "Cargo.toml").write_text("[profile.dev]\ndebug = 0\n[profile.ci]\ndebug = 0\n")
                (directory / "Cargo.lock").write_text(
                    '[[package]]\nname = "local"\ndependencies = ["dep"]\n'
                    '[[package]]\nname = "dep"\nversion = "1.0.1"\nsource = "registry"\n'
                )
            self.assertEqual(check(root), ([], 1))
            lock = root / "fuzz/Cargo.lock"
            lock.write_text(lock.read_text().replace("1.0.1", "1.0.2"))
            manifest = root / "fuzz/Cargo.toml"
            manifest.write_text(manifest.read_text().replace("debug = 0", "debug = 1", 1))
            errors, _ = check(root)
            self.assertEqual(len(errors), 2)
            self.assertIn("1.0.2", errors[0])
            self.assertIn("profile.dev", errors[1])
