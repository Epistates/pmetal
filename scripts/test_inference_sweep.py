"""Offline tests for local inference discovery and result handling."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import inference_sweep as sweep


class SweepTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_split_and_sidecars(self):
        for name in [
            "._data.gguf",
            "mmproj-Q8.gguf",
            "model-00001-of-00002.gguf",
            "model-00002-of-00002.gguf",
            "bad-00002-of-00002.gguf",
        ]:
            (self.root / name).write_bytes(b"x")
        self.assertEqual(
            {p.name: (n, why) for p, n, why in sweep.discover(self.root)},
            {
                "mmproj-Q8.gguf": (1, "vision projector"),
                "model-00001-of-00002.gguf": (2, ""),
                "bad-00002-of-00002.gguf": (1, "incomplete GGUF split"),
            },
        )

    def test_index(self):
        (self.root / "config.json").write_text("{}")
        (self.root / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"x": "x.safetensors", "y": "y.safetensors"}})
        )
        (self.root / "x.safetensors").write_bytes(b"x")
        self.assertEqual(
            sweep.discover(self.root)[0][2], "incomplete safetensors index"
        )
        (self.root / "y.safetensors").write_bytes(b"y")
        self.assertEqual(sweep.discover(self.root), [(self.root, 2, "")])

    def test_mtp_requires_identical_ids_even_when_text_matches(self):
        plain = {
            "generated_token_ids": [1, 2],
            "generated_tokens": 2,
            "text": "hello",
            "stopped_by": "eos",
            "decode_tokens_per_second": 10,
        }
        spec = dict(plain, speculative_acceptance=0.5, decode_tokens_per_second=15)
        self.assertEqual(sweep.compare_mtp(plain, spec)["speedup"], 1.5)
        spec["generated_token_ids"] = [3, 4]
        self.assertFalse(sweep.compare_mtp(plain, spec)["identical"])
        spec["generated_token_ids"] = []
        with self.assertRaises(ValueError):
            sweep.compare_mtp(plain, spec)

    def test_dflash_validates_proposal_counts_and_rate(self):
        report = {
            "greedy": {"identical": True, "speedup": 2, "tok_per_sec": 8},
            "tok_per_sec": 16,
            "num_generated": 16,
            "total_drafted": 8,
            "total_accepted": 6,
            "acceptance_rate": 0.75,
        }
        self.assertTrue(sweep.compare_dflash(report)["identical"])
        for invalid in (
            {"total_drafted": 0},
            {"num_generated": 2},
            {"acceptance_rate": 0.5},
            {"total_accepted": True},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                sweep.compare_dflash(report | invalid)

    def test_dflash_checks_token_ids_even_if_cli_claims_parity(self):
        report = {
            "verification": "tokenwise",
            "greedy": {
                "identical": True,
                "speedup": 0.8,
                "tok_per_sec": 10,
                "generated_token_ids": [1, 2],
            },
            "generated_token_ids": [1, 3],
            "tok_per_sec": 8,
            "num_generated": 2,
            "total_drafted": 1,
            "total_accepted": 0,
            "acceptance_rate": 0,
        }
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            sweep.compare_dflash(report)
        report["greedy"]["identical"] = False
        result = sweep.compare_dflash(report)
        self.assertFalse(result["identical"])
        self.assertEqual(result["verification"], "tokenwise")

    def test_benchmark_excludes_first_token_from_decode(self):
        args = SimpleNamespace(tokens=64, trials=1)
        report = {
            "prompt_tokens": 4032,
            "generation_tokens": 64,
            "decode_steps": 63,
            "trials": [{"prompt_tps": 100, "generation_tps": 21, "peak_memory_gb": 1}],
        }
        self.assertEqual(sweep.benchmark(report, 4032, args)["decode_steps"], 63)
        report["decode_steps"] = 64
        with self.assertRaisesRegex(ValueError, "step count"):
            sweep.benchmark(report, 4032, args)

    def test_invalid_metric(self):
        for value in [None, True, float("inf"), float("nan"), -1]:
            with self.assertRaises(ValueError):
                sweep.finite(value, positive=True)

    def test_runtime_failure_even_with_success_exit(self):
        program = "import sys; print('[pmetal-runtime] exception in [gdn_metal_step]',file=sys.stderr); print('{}')"
        with self.assertRaisesRegex(ValueError, "gdn_metal_step"):
            sweep.invoke(
                self.root, "smoke", [sys.executable, "-c", program], os.environ, 5
            )

    def test_timeout_preserves_command(self):
        with self.assertRaisesRegex(ValueError, "timed out"):
            sweep.invoke(
                self.root,
                "slow",
                [sys.executable, "-c", "import time; time.sleep(5)"],
                os.environ,
                0.1,
            )
        self.assertEqual(
            json.loads((self.root / "slow.command.json").read_text())[
                "timeout_seconds"
            ],
            0.1,
        )

    def test_inventory_skips_build_and_device_probe(self):
        (self.root / "test.gguf").write_bytes(b"x")
        with (
            patch.object(sys, "argv", ["sweep", str(self.root), "--build", "--list"]),
            patch.dict(os.environ, {}, clear=True),
            patch.object(subprocess, "run") as run,
        ):
            self.assertEqual(sweep.main(), 0)
            run.assert_not_called()

    def test_failed_build_does_not_run_stale_binary(self):
        (self.root / "test.gguf").write_bytes(b"x")
        with (
            patch.object(sys, "argv", ["sweep", str(self.root), "--build"]),
            patch.dict(os.environ, {}, clear=True),
            patch.object(subprocess, "run") as run,
        ):
            run.return_value.returncode = 101
            self.assertEqual(sweep.main(), 101)
            run.assert_called_once()
            self.assertIn("sweep", run.call_args.args[0])

    def test_sweep_continues_after_failure(self):
        binary = self.root / "fake"
        binary.write_text("""#!/usr/bin/env python3
import json, os, sys
assert os.environ['HF_HUB_OFFLINE'] == '1'
if '--version' in sys.argv:
    print('test')
elif 'info' in sys.argv:
    print(json.dumps({'metal_available':True}))
elif sys.argv[sys.argv.index('--model')+1].endswith('bad.gguf'):
    print('Error: unsupported architecture ' + 'x'*800, file=sys.stderr)
    sys.exit(7)
elif '--benchmark' in sys.argv:
    print(json.dumps(dict(prompt_tokens=32,generation_tokens=64,trials=[
        dict(prompt_tps=x,generation_tps=2,peak_memory_gb=3) for x in [100,12,10]])))
else:
    print(json.dumps(dict(text='42',prompt_tokens=8,generated_tokens=2,
        time_to_first_token_seconds=.1,model_load_seconds=1,stopped_by='eos',
        first_step_logits=[dict(token_id=4,logit=1)])))
""")
        binary.chmod(0o700)
        for name in ["bad.gguf", "good model.gguf"]:
            (self.root / name).write_bytes(b"x")
        logs = self.root / "logs"
        run = subprocess.run(
            [
                sys.executable,
                sweep.__file__,
                self.root,
                "--build",
                "--bin",
                binary,
                "--logs",
                logs,
                "--windows",
                "96",
            ],
            capture_output=True,
            check=False,
        )
        self.assertEqual(run.returncode, 1, run.stderr)
        report = json.loads(next(logs.glob("*/summary.json")).read_text())
        bad, good = report["models"]
        self.assertIn("exited 7", bad["reason"])
        self.assertIn("unsupported architecture", bad["reason"])
        self.assertEqual(good["status"], "pass")
        self.assertEqual(good["benchmarks"][0]["window_tokens"], 96)
        self.assertEqual(good["benchmarks"][0]["prompt_tps"], 12)

    def test_retrieval_uses_unique_codes_and_fixed_ledger(self):
        ledgers = []
        for depth, index in [(0, 0), (50, 5), (100, 10)]:
            prompt, expected, position = sweep.retrieval_prompt(11, depth)
            self.assertEqual(position, index)
            lines = prompt.splitlines()
            ledger = lines[1:-1]
            ledgers.append(ledger)
            keys, codes = zip(*(line.split("=") for line in ledger))
            self.assertEqual(len(set(keys)), 11)
            self.assertEqual(len(set(codes)), 11)
            self.assertIn(keys[index], lines[-1])
            self.assertEqual(expected, codes[index])
            self.assertEqual(prompt.count(expected), 1)
        self.assertEqual(ledgers, [ledgers[0]] * 3)

    def test_wrong_retrieval_triggers_review(self):
        (self.root / "test.gguf").write_bytes(b"x")
        logs = self.root / "logs"
        argv = [
            "sweep",
            str(self.root),
            "--bin",
            sys.executable,
            "--logs",
            str(logs),
            "--smoke-only",
            "--retrieval-records",
            "1000",
        ]
        smoke = {
            "text": "42",
            "prompt_tokens": 8,
            "generated_tokens": 2,
            "time_to_first_token_seconds": 0.1,
            "model_load_seconds": 1,
            "stopped_by": "eos",
            "first_step_logits": [{"token_id": 4, "logit": 1}],
        }

        def invoke(job, name, command, env, timeout):
            if name == "device":
                return {"metal_available": True}
            if name in ("smoke", "repeat"):
                job.mkdir(exist_ok=True)
                return smoke
            messages = Path(command[command.index("--messages-file") + 1])
            depth = int(name.split("-")[-1])
            prompt, expected, _ = sweep.retrieval_prompt(1000, depth)
            self.assertEqual(json.loads(messages.read_text())[0]["content"], prompt)
            answer = f"code {expected}" if depth == 50 else expected + "\n"
            return dict(smoke, text=answer, prompt_tokens=14050)

        with patch.object(sys, "argv", argv), patch.object(sweep, "invoke", invoke):
            self.assertEqual(sweep.main(), 1)
        row = json.loads(next(logs.glob("*/summary.json")).read_text())["models"][0]
        self.assertEqual(row["status"], "review")
        self.assertEqual([r["exact"] for r in row["retrieval"]], [True, False, True])

    def test_resume_skips_passed_models_and_rejects_binary_drift(self):
        flag_file = self.root / "fail_second"
        flag_file.write_text("1")
        binary = self.root / "fake_resume"
        binary.write_text(f"""#!/usr/bin/env python3
import json, pathlib, sys
if '--version' in sys.argv:
    print('test-v1')
elif 'info' in sys.argv:
    print(json.dumps({{'metal_available': True}}))
elif sys.argv[sys.argv.index('--model')+1].endswith('second.gguf') and pathlib.Path({str(flag_file)!r}).exists():
    print('Error: transient failure', file=sys.stderr)
    sys.exit(1)
else:
    print(json.dumps(dict(text='42', prompt_tokens=8, generated_tokens=2,
        time_to_first_token_seconds=.1, model_load_seconds=1, stopped_by='eos',
        first_step_logits=[dict(token_id=4, logit=1)])))
""")
        binary.chmod(0o700)
        (self.root / "first.gguf").write_bytes(b"a")
        (self.root / "second.gguf").write_bytes(b"bb")
        logs = self.root / "logs"

        first_run = subprocess.run(
            [sys.executable, sweep.__file__, self.root, "--bin", binary, "--logs", logs, "--smoke-only"],
            capture_output=True,
            check=False,
        )
        self.assertEqual(first_run.returncode, 1)
        run_dir = next(logs.iterdir())
        summary_path = run_dir / "summary.json"
        first_summary = json.loads(summary_path.read_text())
        self.assertEqual(first_summary["counts"]["pass"], 1)
        self.assertEqual(first_summary["counts"]["failed"], 1)

        # Fix second model and resume cleanly into the same run_dir.
        flag_file.unlink()
        resumed = subprocess.run(
            [sys.executable, sweep.__file__, self.root, "--bin", binary, "--logs", logs, "--smoke-only", "--resume", run_dir],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(resumed.returncode, 0, resumed.stderr)
        self.assertIn("resumed pass", resumed.stdout)
        resumed_summary = json.loads(summary_path.read_text())
        self.assertEqual(resumed_summary["counts"]["pass"], 2)

        # Mutating the binary must invalidate --resume by binary_sha256 mismatch.
        binary.write_text(binary.read_text() + "\n# changed\n")
        drifted = subprocess.run(
            [sys.executable, sweep.__file__, self.root, "--bin", binary, "--logs", logs, "--smoke-only", "--resume", run_dir],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(drifted.returncode, 0)
        self.assertIn("fingerprint mismatch", drifted.stderr)

    def test_require_quiet_gates_sweep_models(self):
        (self.root / "test.gguf").write_bytes(b"x")
        logs = self.root / "logs"
        argv = [
            "sweep",
            str(self.root),
            "--bin",
            sys.executable,
            "--logs",
            str(logs),
            "--smoke-only",
            "--require-quiet",
        ]
        smoke_resp = {
            "text": "42",
            "prompt_tokens": 8,
            "generated_tokens": 2,
            "time_to_first_token_seconds": 0.1,
            "model_load_seconds": 1,
            "stopped_by": "eos",
            "first_step_logits": [{"token_id": 4, "logit": 1}],
        }
        quiet_sample = {
            "cpu_idle_percent": 95.0,
            "gpu_percent": 2,
            "pressure_level": 1,
            "thermal_state": "nominal",
            "low_power_mode": False,
        }

        def fake_invoke(job, name, command, env, timeout):
            if name == "device":
                return {"metal_available": True}
            job.mkdir(exist_ok=True)
            return smoke_resp

        with (
            patch.object(sys, "argv", argv),
            patch.object(sweep, "invoke", fake_invoke),
            patch.object(sweep._perf_receipt, "idle_sample", return_value=quiet_sample),
            patch.object(sweep._perf_receipt.time, "sleep"),
        ):
            self.assertEqual(sweep.main(), 0)
        report = json.loads(next(logs.glob("*/summary.json")).read_text())
        self.assertTrue(report["require_quiet"])
        self.assertEqual(report["models"][0]["status"], "pass")
        self.assertIn("host_quiet", report["models"][0])
