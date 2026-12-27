"""Regression tests for validation and replay of performance receipts."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import check_qwen_continuations as continuations
import perf_receipt as perf
import quality_receipt as quality


def result(ms=5.0):
    return {
        "elapsed_ms": ms,
        "trace": {
            "model": "fixture@123",
            "snapshot_sha256": "b" * 64,
            "engine_build": "engine-0.1",
            "prompt_token_ids": [2, 3],
            "prompt_tokens": 2,
            "generated_token_ids": [4],
            "generated_tokens": 1,
            "settings": {"temperature": 0, "max_new_tokens": 1, "top_p": 1, "min_p": 0,
                         "top_k": 0, "frequency_penalty": 0, "presence_penalty": 0,
                         "repetition_penalty": 1, "stop_tokens": [10, 11]},
            "stopped_by": "length",
            "seconds": 0.02,
            "model_load_seconds": 0.001,
            "time_to_first_token_seconds": 0.01,
        },
    }


class Receipts(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"slot": side, **result(ms)}
            for side, ms in zip("ABABBA", [1, 999, 10, 5, 5, 10])
        ]

    def score(self):
        return perf.score_trials("fixture", self.rows + self.rows[2:] * 5, 1.0, git_sha="abc", hardware={})

    def test_warmups_and_replay(self):
        with patch.object(perf, "run_timed_command", side_effect=self.rows) as run:
            perf.collect("A", "B", 1)
            self.assertEqual([c.args[0] for c in run.call_args_list], list("ABABBA"))
        self.rows[3]["trace"]["seconds"] = 0.1
        report = self.score()
        self.assertEqual(report["comparison"]["speedup_ratio"], 2)
        self.assertTrue(perf.qualifies(report))
        report["comparison"]["speedup_ratio"] = 99
        del report["receipt_sha256"]
        report["receipt_sha256"] = perf.compute_digest(report)
        self.assertTrue(perf.verify_receipt(report))
        self.assertFalse(perf.qualifies(report))

    def test_load_sampling_waits_before_timing_and_retains_busy_samples(self):
        busy = {"gpu_percent": 96, "cpu_core_percent": 85, "pressure_level": 1}
        quiet = {**busy, "gpu_percent": 5}
        samples = [busy] * 5 + [busy, quiet] + [quiet] * 4
        with (patch.object(perf, "idle_sample", side_effect=samples),
              patch.object(perf.time, "sleep") as sleep,
              patch.object(perf, "run_timed_command", side_effect=self.rows) as run):
            trials = perf.collect("A", "B", 1, sample_load=True)
        self.assertEqual(sleep.call_count, len(samples))
        self.assertEqual(run.call_count, 6)
        self.assertEqual(trials[0]["host_samples"], [busy] * 5)
        self.assertEqual(trials[1]["host_samples"], [busy, quiet])
        self.assertEqual(trials[1]["settle_seconds"], 2.5)

    def test_mac_replay_requires_quiet_final_sample_for_each_process(self):
        quiet = {"gpu_percent": 30, "cpu_core_percent": 250, "pressure_level": 1}
        busy = {**quiet, "cpu_core_percent": 251}
        rows = [{**r, "host_samples": [busy, quiet]} for r in self.rows + self.rows[2:] * 5]
        def score():
            return perf.score_trials("mac", rows, 1, git_sha="abc", hardware={"system": "Darwin"})

        self.assertTrue(perf.qualifies(score()))
        for sample in (busy, {}, None, {**quiet, "gpu_percent": 31}, {**quiet, "pressure_level": 2},
                       {**quiet, "incomplete": True}, {**quiet, "cpu_core_percent": False}):
            rows[-1]["host_samples"] = [quiet, sample]
            receipt = score()
            self.assertFalse(receipt["comparison"]["passed"])
            receipt["comparison"]["passed"] = True
            receipt["receipt_sha256"] = perf.compute_digest(receipt)
            self.assertFalse(perf.qualifies(receipt))
        del rows[-1]["host_samples"]
        self.assertFalse(perf.qualifies(score()))

    def test_continuation_requires_full_decode_and_isolates_runtime_switches(self):
        packed, reuse = "PMETAL_PACKED_GDN", "PMETAL_REUSE_PREFILL_CACHE"
        model = Path.cwd()
        trace = result()["trace"]
        trace["model"] = str(model)
        trace["settings"]["max_new_tokens"] = 64
        trace.update(generated_tokens=64, generated_token_ids=[1] * 64)
        with (patch.dict(os.environ, {packed: "1", reuse: "1"}),
              patch.object(continuations.subprocess, "check_output", return_value=json.dumps(trace)) as run):
            for p, r in ((False, False), (True, False), (False, True), (True, True)):
                continuations.run("pmetal", model, "hello", p, r)
                env = run.call_args.kwargs["env"]
                self.assertEqual((packed in env, reuse in env), (p, r))
            trace.update(generated_tokens=1, generated_token_ids=[10], stopped_by="eos")
            run.return_value = json.dumps(trace)
            with self.assertRaisesRegex(ValueError, "64 generated tokens"):
                continuations.run("pmetal", model, "hello", False, False)

    def test_paired_intervals_and_qualification(self):
        self.assertIsNone(perf.paired_interval([2] * 10, [1] * 10)["ci95"])
        self.assertEqual(perf.paired_interval([2] * 12, [1] * 12)["ci95"], [2, 2])
        self.assertEqual(perf.paired_interval([1, 1] + [2] * 16 + [3, 3], [1] * 20)["ci95"], [2, 2])
        rows = self.rows + self.rows[2:] * 5
        rows[-1] = {**rows[-1], "elapsed_ms": 1}
        rows[-2] = {**rows[-2], "elapsed_ms": 25}
        receipt = perf.score_trials("fixture", rows, 1, git_sha="abc", hardware={})
        self.assertEqual(receipt["comparison"]["speedup_ratio"], 2)
        self.assertLess(receipt["comparison"]["paired_wall"]["ci95"][0], 1)
        self.assertFalse(perf.qualifies(receipt))

    def test_empty_stdout_and_invalid_records(self):
        with self.assertRaises(ValueError):
            perf.run_timed_command("true")
        for key, value in [
            ("generated_token_ids", []), ("generated_token_ids", [False]),
            ("generated_token_ids", [2**32]), ("generated_tokens", 8),
            ("prompt_tokens", 1), ("prompt_token_ids", []),
            ("seconds", float("nan")), ("stopped_by", "interrupted"),
            ("settings", {**result()["trace"]["settings"], "max_new_tokens": 20}),
            ("settings", {"temperature": 0, "max_new_tokens": 1}),
            ("settings", {**result()["trace"]["settings"], "stop_tokens": [True]}),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                perf.normalize_trace({**result()["trace"], key: value})

    def test_inconsistent_repetition_fails(self):
        self.rows[-1]["trace"]["generated_token_ids"] = [5]
        with self.assertRaises(ValueError):
            self.score()

    def test_different_prompt_or_settings_fails(self):
        for row in self.rows:
            if row["slot"] == "A":
                row["trace"]["prompt_token_ids"] = [3, 2]
        with self.assertRaises(ValueError):
            self.score()

    def test_fast_wrong_answer_cannot_qualify(self):
        for row in self.rows:
            if row["slot"] == "B":
                row["trace"]["generated_token_ids"] = [7]
        report = self.score()
        self.assertTrue(perf.verify_receipt(report))
        self.assertFalse(perf.qualifies(report))

    def test_short_or_relaxed_run_cannot_qualify(self):
        for rows, threshold in [(self.rows, 1), (self.rows + self.rows[2:] * 5, 0.5)]:
            receipt = perf.score_trials("fixture", rows, threshold, git_sha="abc", hardware={})
            self.assertFalse(perf.qualifies(receipt))

    def test_snapshot_covers_weights_and_tokenizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "model.safetensors").write_bytes(b"one")
            with self.assertRaises(ValueError):
                perf.snapshot_identity(path)
            (path / "tokenizer.json").write_text("{}")
            first = perf.snapshot_identity(path)
            (path / "._model.safetensors.index.json").write_bytes(b"\xff")
            (path / "._model.safetensors").write_bytes(b"metadata")
            self.assertEqual(first, perf.snapshot_identity(path))
            (path / "tokenizer.json").write_text("[]")
            second = perf.snapshot_identity(path)
            self.assertNotEqual(first, second)
            (path / "model.safetensors").write_bytes(b"two")
            self.assertNotEqual(second, perf.snapshot_identity(path))
        for row in self.rows:
            del row["trace"]["snapshot_sha256"]
        self.assertFalse(perf.qualifies(self.score()))

    def test_snapshot_validates_index_and_nested_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = root / "model.safetensors.index.json"
            for name in ("weights", "tokenizer-compat", "chat_templates"):
                (root / name).mkdir()
            (root / "tokenizer-compat/tokenizer.json").write_text("{}")
            shard = root / "weights/first.safetensors"
            shard.write_bytes(b"one")
            for name in ("../first.safetensors", "weights/missing.safetensors", [], "/tmp/a"):
                index.write_text(json.dumps({"weight_map": {"w": name}}))
                with self.assertRaises(ValueError):
                    perf.snapshot_identity(root)
            index.write_text(json.dumps({"weight_map": {"w": "weights/first.safetensors"}}))
            before = perf.snapshot_identity(root)
            shard.write_bytes(b"two")
            after = perf.snapshot_identity(root)
            self.assertNotEqual(before, after)
            (root / "chat_templates/default.jinja").write_text("new")
            self.assertNotEqual(after, perf.snapshot_identity(root))

    def test_import_cannot_qualify(self):
        report = perf.build_receipt("import", [3], [1], [], "x", "x", git_sha="abc", hardware={})
        self.assertFalse(perf.qualifies(report))
        self.assertFalse(report["comparison"]["passed"])

    def test_quality_replay_requires_matching_raw_evidence(self):
        rows = [{"id": "1", "kind": "logits", "reference": [0, 2],
                 "candidate": [0, 2], "tool_token": 1},
                {"id": "2", "kind": "needle", "expected": "42", "actual": "42"}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows"
            path.write_text("\n".join(map(json.dumps, rows)))
            receipt = quality.score_evidence(path, "test", "model", "q4")
            self.assertTrue(quality.qualifies(receipt, path))
            relaxed = quality.score_evidence(path, "test", "model", "q4", min_top1=0)
            self.assertFalse(quality.qualifies(relaxed, path))
            rows[1]["actual"] = "42 extra"
            path.write_text("\n".join(map(json.dumps, rows)))
            self.assertFalse(quality.qualifies(receipt, path))
            path.write_text(json.dumps(rows[0]))
            with self.assertRaises(ValueError):
                quality.score_evidence(path, "test", "model", "q4")

    def test_large_kl_is_not_clipped_by_probability_underflow(self):
        self.assertAlmostEqual(quality.kl_and_top1_from_logits([[1000, 0]], [[0, 1000]])[0], 1000)

    def test_timing_and_quality_ranges(self):
        for bad in (0, -1, float("nan"), float("inf")):
            self.rows[3]["elapsed_ms"] = bad
            with self.assertRaises(ValueError):
                self.score()
        for bad in (-1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                quality.build_quality_receipt("invalid", 0, bad, 1, 1)

    def test_quality_canonical_json_rejects_non_finite_metadata(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                quality.canonical_json_bytes({"metadata": {"x": bad}})
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                quality.build_quality_receipt(
                    "bad_meta", 0.01, 0.99, 1.0, 1.0, metadata={"x": bad}
                )


if __name__ == "__main__":
    unittest.main()
