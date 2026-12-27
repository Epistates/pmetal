"""Keep the dependency-free contribution path usable from outside the repo."""

import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest

RUNNER = Path(__file__).resolve().parents[1] / "challenges" / "run.py"
runner = runpy.run_path(str(RUNNER))


class ChallengeRunner(unittest.TestCase):
    def invoke(self, *args):
        with tempfile.TemporaryDirectory() as directory:
            return subprocess.run(
                [sys.executable, "-I", "-B", RUNNER, *args],
                cwd=directory,
                env={**os.environ, "PATH": directory},
                capture_output=True,
                text=True,
                timeout=60,
            )

    def test_python_track_needs_no_rust_or_shell(self):
        result = self.invoke("--python-only")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("retrieval-prompt", result.stdout)
        for name, spec in runner["catalog"]().items():
            self.assertEqual(name in result.stdout, spec["solution"].endswith(".py"))

    def test_discovery_does_not_execute_and_unknown_names_fail(self):
        result = self.invoke("--search", "SUPERVISOR")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("supervisor-log-stream", result.stdout)
        self.assertNotIn("retrieval-prompt", result.stdout)
        self.assertIn("unknown challenge", self.invoke("../bad").stderr)

    def test_limits_are_enforced_even_for_zero_weight_criteria(self):
        spec = {"criteria": [{"name": "alloc_bytes", "weight": 0, "max": 0}]}
        for value in [1, True, float("nan"), float("inf")]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                runner["check_result"](spec, json.dumps({"metrics": {"alloc_bytes": value}}))
        self.assertEqual(runner["check_result"]({}, '{"score":0}'), {"score": 0})
