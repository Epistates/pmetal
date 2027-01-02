#!/usr/bin/env python3
"""Run serial, offline inference checks against local GGUF and safetensors models."""

import argparse
import array
import io
import json
import math
import os
import platform
import random
import re
import resource
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import perf_receipt as _perf_receipt

ROOT = Path(__file__).resolve().parents[1]
SPLIT = re.compile(r"(.+)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
PROMPT = "What is 17 + 25? Reply with only the number."


def discover(root):
    """Return (entry point, total bytes, exclusion reason) in size order."""
    models = []
    for directory, dirs, files in os.walk(root, onerror=raise_error):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        folder = Path(directory)
        files = {f for f in files if not f.startswith(".")}
        splits = {}
        for name in sorted(files):
            if not name.lower().endswith(".gguf"):
                continue
            path = folder / name
            if "mmproj" in name.lower():
                models.append((path, path.stat().st_size, "vision projector"))
                continue
            match = SPLIT.fullmatch(name)
            if match:
                prefix, i, n = match.groups()
                splits.setdefault((prefix, int(n)), {})[int(i)] = path
            else:
                models.append((path, path.stat().st_size, ""))
        for (_, count), parts in splits.items():
            first = parts[min(parts)]
            complete = set(parts) == set(range(1, count + 1))
            size = sum(p.stat().st_size for p in parts.values())
            models.append((first, size, "" if complete else "incomplete GGUF split"))

        weights = [f for f in files if f.endswith(".safetensors")]
        if not weights:
            continue
        reason = ""
        if "adapter_model.safetensors" in weights:
            models.append(
                (
                    folder / "adapter_model.safetensors",
                    (folder / "adapter_model.safetensors").stat().st_size,
                    "adapter",
                )
            )
            weights.remove("adapter_model.safetensors")
        if not weights:
            continue
        try:
            config = json.loads((folder / "config.json").read_text())
            names = str(config.get("architectures", [])).lower()
            if "draft" in names or "dflash" in names:
                reason = "draft model"
            elif "model.safetensors" in weights:
                weights = ["model.safetensors"]
            elif "model.safetensors.index.json" in files:
                index = json.loads(
                    (folder / "model.safetensors.index.json").read_text()
                )
                shards = set(index["weight_map"].values())
                if not shards or not shards.issubset(weights):
                    reason = "incomplete safetensors index"
                else:
                    weights = sorted(shards)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            reason = f"invalid checkpoint metadata: {exc}"
        models.append(
            (folder, sum((folder / f).stat().st_size for f in weights), reason)
        )
    return sorted(models, key=lambda m: (m[1], str(m[0])))


def raise_error(error):
    raise error


def save(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def invoke(folder, name, command, env, timeout):
    """Keep stdout, stderr and command metadata even for crashes and timeouts."""
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / name
    out = folder / (name + ".json")
    err = folder / (name + ".stderr.log")
    metadata = {"argv": command}
    ru_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    thread_before = (
        time.clock_gettime_ns(time.CLOCK_THREAD_CPUTIME_ID)
        if hasattr(time, "CLOCK_THREAD_CPUTIME_ID")
        else time.process_time_ns()
    )
    swap_before = _perf_receipt.read_swap_used_bytes()
    started = time.monotonic()
    try:
        with out.open("wb") as stdout, err.open("wb") as stderr:
            result = subprocess.run(
                command,
                check=False,
                stdout=stdout,
                stderr=stderr,
                timeout=timeout,
                env=dict(env, PMETAL_LOG_FILE=str(log) + ".trace.log"),
            )
        metadata["exit_code"] = result.returncode
    except subprocess.TimeoutExpired as exc:
        metadata["timeout_seconds"] = timeout
        raise ValueError(f"{name} timed out after {timeout}s") from exc
    finally:
        ru_after = resource.getrusage(resource.RUSAGE_CHILDREN)
        thread_after = (
            time.clock_gettime_ns(time.CLOCK_THREAD_CPUTIME_ID)
            if hasattr(time, "CLOCK_THREAD_CPUTIME_ID")
            else time.process_time_ns()
        )
        swap_after = _perf_receipt.read_swap_used_bytes()
        metadata["wall_seconds"] = time.monotonic() - started
        metadata["process_cpu_ms"] = round(
            max(
                0.0,
                ((ru_after.ru_utime - ru_before.ru_utime) + (ru_after.ru_stime - ru_before.ru_stime))
                * 1000.0,
            ),
            6,
        )
        metadata["thread_cpu_ms"] = round(max(0.0, (thread_after - thread_before) / 1e6), 6)
        if swap_before is not None and swap_after is not None:
            metadata["swap_delta_bytes"] = max(0, swap_after - swap_before)
        save(folder / (name + ".command.json"), metadata)
    if result.returncode:
        detail = err.read_text(errors="replace").strip()
        error_start = detail.rfind("Error: ")
        detail = detail[error_start:][:600] if error_start >= 0 else detail[-600:]
        raise ValueError(f"{name} exited {result.returncode}: {detail}")
    # Older CLIs can emit a plausible JSON report after a failed MLX operation.
    with err.open(errors="replace") as stream:
        for line in stream:
            if line.startswith("[pmetal-runtime] exception in "):
                raise ValueError(f"{name}: {line.strip()[:600]}")
    report = json.loads(out.read_text())
    if not isinstance(report, dict):
        raise TypeError(f"invalid {name} JSON")
    return report


def finite(value, *, positive=False, signed=False):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or (not signed and value < 0)
        or (positive and value <= 0)
    ):
        raise ValueError(f"invalid metric {value!r}")
    return value


def smoke(report):
    text = report["text"]
    if not isinstance(text, str) or not text.strip() or "\ufffd" in text:
        raise ValueError("empty or malformed generated text")
    for key in ("prompt_tokens", "generated_tokens", "time_to_first_token_seconds"):
        finite(report[key], positive=True)
    logits = report["first_step_logits"]
    if not logits:
        raise ValueError("missing first-step logits")
    scores = [finite(entry["logit"], signed=True) for entry in logits]
    if scores != sorted(scores, reverse=True):
        raise ValueError("unordered first-step logits")
    return {
        "text": text,
        "tokens": report["generated_tokens"],
        "stop": report["stopped_by"],
        "ttft_s": report["time_to_first_token_seconds"],
        "load_s": finite(report["model_load_seconds"]),
        "top_token": finite(logits[0]["token_id"]),
        "answer_matches": text.strip().rstrip(".") == "42",
    }


def benchmark(report, length, args):
    trials = report["trials"]
    if (report["prompt_tokens"], report["generation_tokens"], len(trials)) != (
        length,
        args.tokens,
        args.trials,
    ):
        raise ValueError("benchmark workload mismatch")
    metrics = {"prompt_tokens": length, "window_tokens": length + args.tokens}
    if "decode_steps" in report:
        steps = report["decode_steps"]
        if type(steps) is not int or steps != args.tokens - 1:
            raise ValueError("benchmark decode step count mismatch")
        metrics["decode_steps"] = steps
    for key in ("prompt_tps", "generation_tps"):
        positive = key == "prompt_tps" or args.tokens > 1
        samples = [finite(r[key], positive=positive) for r in trials]
        metrics[key] = statistics.median(samples)
    peak = max(finite(r["peak_memory_gb"]) for r in trials)
    metrics["peak_memory_gb"] = peak if peak > 0 else None
    return metrics


SPEC_PROMPT = (
    "Write a Python function that merges two sorted lists. Include a short example."
)


def compare_dflash(report):
    greedy = report["greedy"]
    rate = finite(report["acceptance_rate"])
    generated = report["num_generated"]
    drafted = report["total_drafted"]
    accepted = report["total_accepted"]
    if (
        any(type(n) is not int for n in (generated, drafted, accepted))
        or drafted <= 0
        or not 0 <= accepted < generated
        or accepted > drafted
        or not math.isclose(rate, accepted / drafted, rel_tol=1e-6)
        or not isinstance(greedy["identical"], bool)
    ):
        raise ValueError("invalid DFlash comparison")
    ids = report.get("generated_token_ids")
    baseline = greedy.get("generated_token_ids")
    if (ids is not None or baseline is not None) and (
        not isinstance(ids, list)
        or not isinstance(baseline, list)
        or len(ids) != generated
        or any(type(t) is not int or t < 0 for t in ids + baseline)
        or (ids == baseline) != greedy["identical"]
    ):
        raise ValueError("inconsistent DFlash token comparison")
    return {
        "verification": report.get("verification", "unspecified"),
        "identical": greedy["identical"],
        "first_difference": greedy.get("first_difference"),
        "generated": generated,
        "drafted": drafted,
        "accepted": accepted,
        "acceptance_rate": rate,
        "speedup": finite(greedy["speedup"], positive=True),
        "tok_per_sec": finite(report["tok_per_sec"], positive=True),
        "greedy_tok_per_sec": finite(greedy["tok_per_sec"], positive=True),
    }


def compare_mtp(plain, speculative):
    for report in (plain, speculative):
        ids = report["generated_token_ids"]
        if (
            not isinstance(ids, list)
            or not ids
            or len(ids) != report["generated_tokens"]
        ):
            raise ValueError("missing or incomplete generated token IDs")
    acceptance = finite(speculative["speculative_acceptance"])
    if acceptance > 1:
        raise ValueError("invalid MTP acceptance rate")
    baseline = finite(plain["decode_tokens_per_second"], positive=True)
    speed = finite(speculative["decode_tokens_per_second"], positive=True)
    return {
        "identical": plain["generated_token_ids"] == speculative["generated_token_ids"]
        and plain["stopped_by"] == speculative["stopped_by"],
        "acceptance_rate": acceptance,
        "speedup": speed / baseline,
        "decode_tps": speed,
        "greedy_decode_tps": baseline,
    }


def inference_command(binary, model):
    return [binary, "infer", "--model", model, "--json", "--seed", "42"]


def _sample_range_offsets(rng, span, count):
    """Match ``rng.sample(range(span), count)`` using compact storage."""
    if count <= 256:
        selected = set()
        selected_add = selected.add
        randbelow = rng._randbelow
        out = [0] * count
        for i in range(count):
            j = randbelow(span)
            while j in selected:
                j = randbelow(span)
            selected_add(j)
            out[i] = j
        return out
    seen = bytearray((span + 7) >> 3)
    out = array.array("I", [0]) * count
    randbelow = rng._randbelow
    for i in range(count):
        j = randbelow(span)
        bidx = j >> 3
        mask = 1 << (j & 7)
        while seen[bidx] & mask:
            j = randbelow(span)
            bidx = j >> 3
            mask = 1 << (j & 7)
        seen[bidx] |= mask
        out[i] = j
    return out


def retrieval_prompt(records, depth):
    """Keep the same ledger across queries. Sample without replacement."""
    rng = random.Random(42)
    index = (records - 1) * depth // 100
    setsize = 21 + (4 ** math.ceil(math.log(records * 3, 4)) if records > 5 else 0)
    out = io.StringIO()
    write = out.write
    write("Each line gives an account number and its access code.\n")
    if 400000 <= setsize:
        keys = rng.sample(range(100000, 500000), records)
        codes = rng.sample(range(500000, 1000000), records)
        key = keys[index]
        answer = codes[index]
        for k, c in zip(keys, codes):
            write(f"{k}={c}\n")
        del keys, codes
    else:
        keys = _sample_range_offsets(rng, 400000, records)
        key = 100000 + keys[index]
        randbelow = rng._randbelow
        answer = 0
        if records <= 256:
            seen = set()
            seen_add = seen.add
            for i in range(records):
                j = randbelow(500000)
                while j in seen:
                    j = randbelow(500000)
                seen_add(j)
                code = 500000 + j
                if i == index:
                    answer = code
                write(f"{100000 + keys[i]}={code}\n")
        else:
            seen = bytearray((500000 + 7) >> 3)
            for i in range(records):
                j = randbelow(500000)
                bidx = j >> 3
                mask = 1 << (j & 7)
                while seen[bidx] & mask:
                    j = randbelow(500000)
                    bidx = j >> 3
                    mask = 1 << (j & 7)
                seen[bidx] |= mask
                code = 500000 + j
                if i == index:
                    answer = code
                write(f"{100000 + keys[i]}={code}\n")
        del seen, keys
    write(
        f"What is the access code for account {key}? "
        "Reply with only the six digits."
    )
    return out.getvalue(), str(answer), index


def run_retrieval(job, base, env, args, depth):
    prompt, expected, index = retrieval_prompt(args.retrieval_records, depth)
    name = f"retrieval-{args.retrieval_records}-{depth}"
    messages = job / f"{name}.messages.json"
    save(messages, [{"role": "user", "content": prompt}])
    command = [
        *base,
        "--chat",
        "--no-thinking",
        "--messages-file",
        str(messages),
        "--max-tokens",
        "16",
        "--temperature",
        "0",
    ]
    report = invoke(job, name, command, env, args.timeout)
    tokens = report["prompt_tokens"]
    if type(tokens) is not int or tokens < args.retrieval_records:
        raise ValueError("invalid retrieval prompt length")
    answer = report["text"]
    if not isinstance(answer, str):
        raise TypeError("invalid retrieval output")
    return {
        "records": args.retrieval_records,
        "depth_percent": depth,
        "record_index": index,
        "prompt_tokens": tokens,
        "expected": expected,
        "answer": answer,
        "exact": answer.strip() == expected,
        "ttft_s": finite(report["time_to_first_token_seconds"], positive=True),
    }


def run_speculative(kind, job, binary, model, env, args):
    if kind == "dflash":
        command = [
            binary,
            "dflash",
            "--target",
            model,
            "--draft",
            str(args.dflash.resolve()),
            "--prompt",
            SPEC_PROMPT,
            "--max-new-tokens",
            str(args.tokens),
            "--compare-greedy",
            "--json",
        ]
        if args.dflash_block_verify:
            command.append("--block-verify")
        return compare_dflash(invoke(job, kind, command, env, args.timeout))
    greedy = [
        *inference_command(binary, model),
        "--chat",
        "--no-thinking",
        "--temperature",
        "0",
        "--prompt",
        SPEC_PROMPT,
        "--max-tokens",
        str(args.tokens),
    ]
    mtp = [*greedy, "--mtp"]
    if args.mtp_model:
        mtp.extend(["--mtp-model", str(args.mtp_model.resolve())])
    plain = invoke(job, "mtp-baseline", greedy, env, args.timeout)
    return compare_mtp(plain, invoke(job, kind, mtp, env, args.timeout))


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root",
        type=Path,
        nargs="?",
        default=Path(
            os.environ.get("PMETAL_MODEL_DIR", "~/.lmstudio/models")
        ).expanduser(),
    )
    parser.add_argument(
        "--bin",
        type=Path,
        default=os.environ.get("PMETAL_BIN"),
        help="reuse this executable (or PMETAL_BIN) without building",
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="build the optimized inference CLI unless an executable is supplied",
    )
    parser.add_argument(
        "--list", action="store_true", help="inventory only, no device or binary needed"
    )
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        help="case-insensitive path substring, repeatable",
    )
    parser.add_argument(
        "--max-gib",
        type=float,
        default=24,
        help="maximum total weight file size in GiB, 0 for unlimited",
    )
    parser.add_argument("--logs", type=Path, default=ROOT / "logs/inference")
    lengths = parser.add_mutually_exclusive_group()
    lengths.add_argument(
        "--contexts",
        nargs="+",
        type=positive,
        help="synthetic prompt lengths (default 128 512)",
    )
    lengths.add_argument(
        "--windows",
        nargs="+",
        type=positive,
        help="total lengths including generated tokens",
    )
    parser.add_argument(
        "--dflash", type=Path, help="compare a local draft with greedy decoding"
    )
    parser.add_argument(
        "--dflash-block-verify",
        action="store_true",
        help="force experimental batched verification for Qwen4 (can change tokens)",
    )
    parser.add_argument(
        "--mtp",
        action="store_true",
        help="compare bundled Qwen MTP with greedy decoding",
    )
    parser.add_argument(
        "--mtp-model",
        type=Path,
        help="compare a separate Qwen MTP checkpoint with greedy decoding",
    )
    parser.add_argument(
        "--tokens", type=positive, default=64, help="benchmark generation length"
    )
    parser.add_argument("--trials", type=positive, default=3)
    parser.add_argument(
        "--timeout", type=positive, default=600, help="seconds per CLI invocation"
    )
    parser.add_argument(
        "--retrieval-records",
        type=positive,
        help="test exact lookup among 3 to 400000 account records",
    )
    parser.add_argument(
        "--retrieval-depths",
        type=int,
        nargs="+",
        help="percent positions in the ledger (default 0 50 100)",
    )
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument(
        "--shared",
        action="store_true",
        help="disable the native bridge for comparisons",
    )
    parser.add_argument(
        "--cpu-mlx",
        type=Path,
        help="diagnostic only: directory with matching CPU-only libmlx.dylib",
    )
    parser.add_argument(
        "--require-quiet",
        action="store_true",
        help="wait until CPU idle >= 90%%, GPU <= 10%%, thermal nominal, Low Power Mode off before each model",
    )
    parser.add_argument(
        "--quiet-timeout",
        type=float,
        default=60.0,
        help="seconds to wait for a quiet host when --require-quiet is enabled",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="resume an interrupted sweep directory (validates platform, binary digest, and workload)",
    )
    args = parser.parse_args()
    if not args.root.is_dir() or args.max_gib < 0 or not math.isfinite(args.max_gib):
        parser.error("provide a model directory and nonnegative --max-gib")
    if args.retrieval_records and not 3 <= args.retrieval_records <= 400000:
        parser.error("--retrieval-records must be between 3 and 400000")
    if args.retrieval_depths and (
        not args.retrieval_records
        or any(d < 0 or d > 100 for d in args.retrieval_depths)
    ):
        parser.error(
            "--retrieval-depths requires --retrieval-records and percentages 0 to 100"
        )
    if args.windows and min(args.windows) <= args.tokens:
        parser.error("each window must exceed --tokens")
    if args.smoke_only and (args.windows or args.contexts):
        parser.error("--smoke-only skips throughput workloads")
    args.contexts = (
        [n - args.tokens for n in args.windows]
        if args.windows
        else args.contexts or [128, 512]
    )
    for path in (args.dflash, args.mtp_model):
        if path and not path.is_dir():
            parser.error(f"expected a local checkpoint directory: {path}")
    variants = []
    if args.dflash_block_verify and not args.dflash:
        parser.error("--dflash-block-verify requires --dflash")
    if args.dflash:
        variants.append("dflash")
    if args.mtp or args.mtp_model:
        variants.append("mtp")
    if variants and (not args.only or args.tokens < 2):
        parser.error(
            "speculative comparisons need --only to select compatible targets and --tokens >= 2"
        )
    rows = []
    for path, size, reason in discover(args.root.resolve()):
        if args.only and not any(
            x.casefold() in str(path).casefold() for x in args.only
        ):
            continue
        if not reason and not size:
            reason = "empty weights"
        if not reason and args.max_gib and size > args.max_gib * 2**30:
            reason = "over size limit"
        invalid = reason.startswith(("empty", "invalid", "incomplete"))
        status = "invalid" if invalid else "skip" if reason else "pending"
        rows.append(
            {"model": str(path), "bytes": size, "status": status, "reason": reason}
        )
        print(f"{size / 2**30:6.2f} GiB  {reason or 'selected':20}  {path}")
    selected = [r for r in rows if r["status"] == "pending"]
    print(f"{len(selected)} selected out of {len(rows)} entries", flush=True)
    if args.list:
        return int(not selected or any(r["status"] == "invalid" for r in rows))
    if not selected:
        parser.error("no standalone checkpoints selected")
    if args.bin is None and args.build:
        result = subprocess.run(
            [
                "cargo",
                "build",
                "--locked",
                "--profile",
                "sweep",
                "-p",
                "pmetal",
                "--no-default-features",
                "--features",
                "cli",
                "--bin",
                "pmetal",
            ],
            cwd=ROOT,
            check=False,
        )
        if result.returncode:
            return result.returncode
        args.bin = Path(os.environ.get("CARGO_TARGET_DIR", "target")) / "sweep/pmetal"
        args.bin = ROOT / args.bin
    if args.bin is None:
        args.bin = ROOT / "target/release/pmetal"
    binary = str(args.bin.resolve())
    if not args.bin.is_file() or not os.access(binary, os.X_OK):
        parser.error(
            f"missing or non-executable binary {binary}. Use --build or pass --bin"
        )
    env = dict(os.environ, HF_HUB_OFFLINE="1", PMETAL_RUNTIME_LOG_ERRORS="1")
    if args.cpu_mlx:
        if not (args.cpu_mlx / "libmlx.dylib").is_file():
            parser.error("missing CPU MLX dylib")
        env["DYLD_LIBRARY_PATH"] = str(args.cpu_mlx.resolve())
    if args.shared or args.cpu_mlx:
        env["PMETAL_DISABLE_NATIVE_BRIDGE"] = "1"
    mode = "cpu-diagnostic" if args.cpu_mlx else "metal"
    build_meta = _perf_receipt.detect_build_metadata(binary)
    workload_pin = {
        "mode": mode,
        "platform": platform.platform(),
        "binary_sha256": build_meta.get("binary_sha256"),
        "build_profile": build_meta.get("profile"),
        "native_disabled": "PMETAL_DISABLE_NATIVE_BRIDGE" in env,
        "contexts": list(args.contexts),
        "tokens": args.tokens,
        "trials": args.trials,
        "smoke_only": args.smoke_only,
        "require_quiet": args.require_quiet,
    }

    resumed_passed = {}
    if args.resume:
        resume_target = args.resume.resolve()
        folder = resume_target.parent if resume_target.is_file() else resume_target
        prev_summary_path = resume_target if resume_target.is_file() else folder / "summary.json"
        if not prev_summary_path.is_file():
            parser.error(f"--resume summary not found: {prev_summary_path}")
        prev = json.loads(prev_summary_path.read_text(encoding="utf-8"))
        prev_pin = prev.get("workload_pin")
        if prev_pin != workload_pin:
            parser.error(
                "--resume fingerprint mismatch (platform, binary digest, or workload flags changed)"
            )
        for prev_row in prev.get("models", []):
            if prev_row.get("status") == "pass":
                resumed_passed[prev_row["model"]] = prev_row
        print(f"Resuming sweep in {folder} ({len(resumed_passed)} passed model(s) reused)", flush=True)
    else:
        folder = args.logs.resolve() / datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        folder.mkdir(parents=True, mode=0o700)
        print(f"Results in {folder}", flush=True)

    summary = {
        "mode": mode,
        "binary": binary,
        "build": build_meta,
        "workload_pin": workload_pin,
        "platform": platform.platform(),
        "native_disabled": "PMETAL_DISABLE_NATIVE_BRIDGE" in env,
        "require_quiet": args.require_quiet,
        "command": sys.argv,
        "models": rows,
    }

    def checkpoint():
        save(folder / "summary.json", summary)
        save(folder / "summary.partial.json", summary)

    checkpoint()
    try:
        summary["version"] = subprocess.check_output(
            [binary, "--version"], env=env, text=True, timeout=30
        ).strip()
        info = invoke(folder, "device", [binary, "info", "--json"], env, 60)
        summary["device"] = info
        if not args.cpu_mlx and info.get("metal_available") is not True:
            raise ValueError("Metal unavailable. Run from a GPU-enabled macOS session.")
    except (OSError, ValueError, TypeError, subprocess.SubprocessError) as e:
        summary["error"] = str(e)
        checkpoint()
        print(e, file=sys.stderr)
        return 2
    for i, row in enumerate(selected, 1):
        if row["model"] in resumed_passed:
            row.update(resumed_passed[row["model"]])
            checkpoint()
            print(f"[{i}/{len(selected)}] {row['model']} (resumed pass)", flush=True)
            continue
        job = folder / f"{i:03d}"
        row.update(directory=job.name, status="running", benchmarks=[])
        checkpoint()
        print(f"[{i}/{len(selected)}] {row['model']}", flush=True)
        if args.require_quiet:
            try:
                row["host_quiet"] = _perf_receipt._wait_for_host_sample(
                    require_quiet=True,
                    quiet_timeout_s=args.quiet_timeout,
                )
            except ValueError as exc:
                row.update(status="failed", reason=str(exc))
                print(f"  failed: {exc}", file=sys.stderr, flush=True)
                checkpoint()
                continue
        base = inference_command(binary, row["model"])
        check = [
            *base,
            "--chat",
            "--no-thinking",
            "--prompt",
            PROMPT,
            "--max-tokens",
            "24",
            "--temperature",
            "0",
            "--top-logits",
            "5",
        ]
        try:
            first = smoke(invoke(job, "smoke", check, env, args.timeout))
            row["smoke"] = first
            checkpoint()
            second = smoke(invoke(job, "repeat", check, env, args.timeout))
            row["repeatable"] = all(
                first[k] == second[k] for k in ("text", "tokens", "stop", "top_token")
            )
            print(
                f"  answer={first['text']!r} repeatable={row['repeatable']} ttft={first['ttft_s']:.3f}s",
                flush=True,
            )
            comparisons = row["comparisons"] = {}
            for kind in variants:
                try:
                    comparisons[kind] = run_speculative(
                        kind, job, binary, row["model"], env, args
                    )
                except (
                    OSError,
                    ValueError,
                    TypeError,
                    KeyError,
                    IndexError,
                    OverflowError,
                ) as exc:
                    comparisons[kind] = {"error": str(exc)}
                print(f"  {kind}: {comparisons[kind]}", flush=True)
                checkpoint()
            retrieval = row["retrieval"] = []
            if args.retrieval_records:
                for depth in dict.fromkeys(args.retrieval_depths or [0, 50, 100]):
                    result = run_retrieval(job, base, env, args, depth)
                    retrieval.append(result)
                    checkpoint()
                    print(f"  retrieval: {result}", flush=True)
            if not args.smoke_only:
                for length in dict.fromkeys(args.contexts):
                    command = [
                        *base,
                        "--benchmark",
                        "--benchmark-prompt-tokens",
                        str(length),
                        "--benchmark-iters",
                        str(args.trials),
                        "--max-tokens",
                        str(args.tokens),
                    ]
                    result = benchmark(
                        invoke(job, f"bench-{length}", command, env, args.timeout),
                        length,
                        args,
                    )
                    row["benchmarks"].append(result)
                    checkpoint()
                    print(
                        f"  {length} tokens: prefill {result['prompt_tps']:.2f} tok/s, decode {result['generation_tps']:.2f} tok/s, peak GB {result['peak_memory_gb']}",
                        flush=True,
                    )
            if any("error" in c for c in comparisons.values()):
                row.update(status="failed", reason="speculative comparison failed")
            elif any(not c["identical"] for c in comparisons.values()):
                row.update(
                    status="review", reason="speculative tokens differ from greedy"
                )
            elif any(not result["exact"] for result in retrieval):
                row.update(status="review", reason="retrieval answer mismatch")
            elif not row["repeatable"]:
                row.update(status="review", reason="greedy output changed on repeat")
            elif not first["answer_matches"]:
                row.update(status="review", reason="expected 42")
            else:
                row["status"] = "pass"
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            OverflowError,
        ) as exc:
            row.update(status="failed", reason=str(exc))
            print(f"  failed: {exc}", file=sys.stderr, flush=True)
        checkpoint()
    counts = {
        state: sum(row["status"] == state for row in rows)
        for state in ("pass", "review", "failed", "invalid", "skip")
    }
    summary["counts"] = counts
    checkpoint()
    partial_file = folder / "summary.partial.json"
    if partial_file.is_file():
        partial_file.unlink()
    print(mode, counts, folder / "summary.json")
    return int(any(counts[k] for k in ("review", "failed", "invalid")))


if __name__ == "__main__":
    sys.exit(main())
