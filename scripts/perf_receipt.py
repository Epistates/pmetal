#!/usr/bin/env python3
"""Generate tamper-evident SHA-256 ABBA benchmark receipts (stdlib-only).

Interleaves baseline (A) and candidate (B) measurements in ``A, B, B, A`` order
to cancel thermal drift and background noise, computes median/IQR and speedup,
checks ``token_sha256`` parity, attaches git SHA + hardware metadata, and seals
the canonical JSON payload with a SHA-256 receipt digest.

Usage:
    python3 scripts/perf_receipt.py --self-test
    python3 scripts/perf_receipt.py --name pld_decode --baseline-ms 12.4,12.6 --candidate-ms 7.8,7.9 \\
        --baseline-sha abc123 --candidate-sha abc123 --out receipt.json
    python3 scripts/perf_receipt.py --name fwht --cmd-a "..." --cmd-b "..." --pairs 6
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import platform
import re
import resource
import shlex
import shutil
import subprocess
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_SECRET_ENV_NAMES = frozenset({
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "PMETAL_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GITHUB_TOKEN",
    "GH_TOKEN",
    "CARGO_REGISTRY_TOKEN",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "PYPI_TOKEN",
    "TWINE_PASSWORD",
})
_SECRET_ENV_PREFIXES = (
    "AWS_",
    "AZURE_",
    "GCP_",
    "APPLE_",
    "TAURI_SIGNING_",
    "PMETAL_SIGN_",
)
_SECRET_ENV_RE = re.compile(
    r"(?:^|_)(?:TOKEN|SECRET|PASSWORD|PASSWD|API_?KEY|PRIVATE_?KEY|CREDENTIAL|ACCESS_KEY)(?:_|$)",
    re.IGNORECASE,
)


def scrub_child_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return a copy of ``base_env`` with secret/credential variables removed."""
    source = os.environ if base_env is None else base_env
    cleaned: dict[str, str] = {}
    for key, value in source.items():
        upper = key.upper()
        if (
            upper in _SECRET_ENV_NAMES
            or upper.startswith(_SECRET_ENV_PREFIXES)
            or _SECRET_ENV_RE.search(upper)
        ):
            continue
        cleaned[key] = value
    cleaned["PMETAL_RECEIPT_TRACE"] = "1"
    return cleaned


def sign_receipt_bytes(data: bytes, key_path: Path, scheme: str) -> str:
    """Sign canonical receipt bytes using HMAC-SHA256 (stdlib) or Ed25519 (openssl)."""
    import base64

    if scheme == "hmac-sha256":
        import hmac

        key = key_path.read_bytes().strip()
        if not key:
            raise ValueError("HMAC signing key file is empty")
        return "hmac-sha256:" + hmac.new(key, data, hashlib.sha256).hexdigest()
    if scheme == "ed25519":
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            msg_path = Path(tmp) / "receipt.bin"
            sig_path = Path(tmp) / "receipt.sig"
            msg_path.write_bytes(data)
            subprocess.run(
                [
                    "openssl", "pkeyutl", "-sign",
                    "-inkey", str(key_path),
                    "-rawin",
                    "-in", str(msg_path),
                    "-out", str(sig_path),
                ],
                check=True,
                capture_output=True,
            )
            return "ed25519:" + base64.b64encode(sig_path.read_bytes()).decode("ascii")
    raise ValueError(f"unsupported signature scheme: {scheme!r}")


def verify_receipt_signature(data: bytes, signature: str, key_path: Path) -> bool:
    """Verify a detached ``hmac-sha256:<hex>`` or ``ed25519:<b64>`` signature."""
    import base64
    import hmac

    sig = signature.strip()
    if sig.startswith("hmac-sha256:"):
        key = key_path.read_bytes().strip()
        if not key:
            return False
        expected = hmac.new(key, data, hashlib.sha256).hexdigest()
        return hmac.compare_digest(sig[len("hmac-sha256:"):], expected)
    if sig.startswith("ed25519:"):
        import tempfile

        try:
            raw_sig = base64.b64decode(sig[len("ed25519:"):], validate=True)
        except ValueError:
            return False
        with tempfile.TemporaryDirectory() as tmp:
            msg_path = Path(tmp) / "receipt.bin"
            sig_path = Path(tmp) / "receipt.sig"
            msg_path.write_bytes(data)
            sig_path.write_bytes(raw_sig)
            proc = subprocess.run(
                [
                    "openssl", "pkeyutl", "-verify",
                    "-pubin",
                    "-inkey", str(key_path),
                    "-rawin",
                    "-in", str(msg_path),
                    "-sigfile", str(sig_path),
                ],
                check=False,
                capture_output=True,
            )
            return proc.returncode == 0
    return False


RECEIPT_SCHEMA = "pmetal.perf_receipt.v3"
PARTIAL_CHECKPOINT_SCHEMA = "pmetal.perf_partial.v1"
_SWAP_USED_RE = re.compile(r"used\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*([BKMGTP]?)", re.IGNORECASE)
_FOOTPRINT_RE = re.compile(r"^\s*(\d+)\s+peak memory footprint\s*$", re.MULTILINE)
_THERM_LIMIT_RE = re.compile(r"CPU_Speed_Limit\s*=\s*(\d+)")
_THERM_LEVEL_RE = re.compile(r"Thermal_Level\s*=\s*(\d+)")
_LOW_POWER_RE = re.compile(r"lowpowermode\s+(\d+)", re.IGNORECASE)
_UNIT_MULT = {
    "": 1,
    "B": 1,
    "K": 1024,
    "M": 1024**2,
    "G": 1024**3,
    "T": 1024**4,
    "P": 1024**5,
}
_CANONICAL_ENCODER = json.JSONEncoder(allow_nan=False, sort_keys=True, separators=(",", ":"))
_ENCODE_STR = json.JSONEncoder(allow_nan=False).encode


def _update_canonical_json(
    update: Any, value: Any, *, skip_key: str | None = None, depth: int = 0
) -> None:
    """Stream canonical UTF-8 JSON directly into a hashlib updater with near-zero scratch."""
    t = type(value)
    if value is None:
        update(b"null")
    elif t is bool:
        update(b"true" if value else b"false")
    elif t is int:
        update(str(value).encode("ascii"))
    elif t is float:
        if not math.isfinite(value):
            raise ValueError("Out of range float values are not JSON compliant")
        update(repr(value).encode("ascii"))
    elif t is str:
        update(_ENCODE_STR(value).encode("utf-8"))
    elif t is list or t is tuple:
        if depth > 64:
            update(_CANONICAL_ENCODER.encode(value).encode("utf-8"))
            return
        update(b"[")
        first = True
        for item in value:
            if first:
                first = False
            else:
                update(b",")
            _update_canonical_json(update, item, depth=depth + 1)
        update(b"]")
    elif t is dict:
        if depth > 64:
            update(_CANONICAL_ENCODER.encode(value).encode("utf-8"))
            return
        update(b"{")
        first = True
        for key in sorted(value):
            if skip_key is not None and key == skip_key:
                continue
            if type(key) is not str:
                update(_CANONICAL_ENCODER.encode(value).encode("utf-8"))
                return
            if first:
                first = False
            else:
                update(b",")
            update(_ENCODE_STR(key).encode("utf-8"))
            update(b":")
            _update_canonical_json(update, value[key], depth=depth + 1)
        update(b"}")
    else:
        update(_CANONICAL_ENCODER.encode(value).encode("utf-8"))


def _validate_json_value(value: Any, depth: int = 0) -> None:
    """Verify JSON-serializability with finite numbers without allocating JSON text."""
    t = type(value)
    if value is None or t is bool or t is int or t is str:
        return
    if t is float:
        if not math.isfinite(value):
            raise ValueError("Out of range float values are not JSON compliant")
        return
    if (t is list or t is tuple) and depth <= 64:
        for item in value:
            _validate_json_value(item, depth + 1)
        return
    if t is dict and depth <= 64:
        for key, item in value.items():
            if type(key) is not str:
                _CANONICAL_ENCODER.encode(value)
                return
            _validate_json_value(item, depth + 1)
        return
    _CANONICAL_ENCODER.encode(value)


def canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    """Serialize a dict deterministically for SHA-256 digesting."""
    return _CANONICAL_ENCODER.encode(payload).encode("utf-8")


def compute_digest(payload_without_digest: dict[str, Any]) -> str:
    """Return lowercase hex SHA-256 over the canonical JSON representation."""
    digest = hashlib.sha256()
    _update_canonical_json(digest.update, payload_without_digest)
    return digest.hexdigest()


def percentile(values: list[float], q: float) -> float:
    """Linearly interpolated percentile for ``q`` in ``[0.0, 1.0]``."""
    if not values:
        raise ValueError("percentile requires a non-empty list")
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    pos = q * (len(s) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(s[lo])
    frac = pos - lo
    return float(s[lo] * (1.0 - frac) + s[hi] * frac)


def summarize_samples(samples_ms: list[float]) -> dict[str, float]:
    """Compute count, min, max, median, q1, q3, and IQR for timing samples (ms)."""
    if not samples_ms:
        raise ValueError("samples_ms must not be empty")
    q1 = percentile(samples_ms, 0.25)
    med = percentile(samples_ms, 0.50)
    q3 = percentile(samples_ms, 0.75)
    return {
        "count": len(samples_ms),
        "min_ms": round(min(samples_ms), 6),
        "max_ms": round(max(samples_ms), 6),
        "median_ms": round(med, 6),
        "q1_ms": round(q1, 6),
        "q3_ms": round(q3, 6),
        "iqr_ms": round(q3 - q1, 6),
    }


def detect_git_sha() -> str:
    """Return current HEAD commit SHA or 'unknown' if git is unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return proc.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def detect_hardware_info() -> dict[str, str]:
    """Collect lightweight host platform and CPU metadata (stdlib only)."""
    info = {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_brand": platform.processor() or "unknown",
    }
    if sys.platform == "darwin":
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=True,
                timeout=3,
            )
            brand = proc.stdout.strip()
            if brand:
                info["cpu_brand"] = brand
        except (OSError, subprocess.SubprocessError):
            pass
    return info


def host_state():
    """Sample outside the timed region. pmset reports warnings, not die temperature."""
    state = {}
    if sys.platform == "darwin":
        for name, cmd in [
            ("power", ["pmset", "-g", "batt"]),
            ("thermal", ["pmset", "-g", "therm"]),
            ("swap", ["sysctl", "-n", "vm.swapusage"]),
            ("pressure_level", ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"]),
            ("memory_bytes", ["sysctl", "-n", "hw.memsize"]),
        ]:
            try:
                value = subprocess.check_output(cmd, timeout=3, text=True).strip()
            except (OSError, subprocess.SubprocessError):
                continue
            if value:
                state[name] = value.splitlines()[0] if name == "power" else value
    return state


def parse_swap_used_bytes(raw: str) -> int | None:
    """Parse exact swap used bytes from ``sysctl -n vm.swapusage`` output."""
    match = _SWAP_USED_RE.search(raw)
    if not match:
        return None
    value = float(match.group(1))
    unit = match.group(2).upper()
    if not math.isfinite(value) or value < 0:
        return None
    return int(round(value * _UNIT_MULT.get(unit, 1)))


def read_swap_used_bytes() -> int | None:
    """Read current macOS swap usage in bytes, or None off macOS."""
    if sys.platform != "darwin":
        return None
    try:
        raw = subprocess.check_output(
            ["sysctl", "-n", "vm.swapusage"], text=True, timeout=3
        )
        return parse_swap_used_bytes(raw)
    except (OSError, subprocess.SubprocessError):
        return None


def parse_peak_footprint_bytes(stderr_text: str) -> int | None:
    """Extract exact Mach ``task_vm_info.phys_footprint`` from ``/usr/bin/time -l`` stderr."""
    match = _FOOTPRINT_RE.search(stderr_text)
    if not match:
        return None
    return int(match.group(1))


def parse_thermal_state(therm_output: str) -> str:
    """Classify ``pmset -g therm`` output into nominal/fair/serious/critical."""
    lower = therm_output.lower()
    if "no thermal warning" in lower:
        return "nominal"
    level_m = _THERM_LEVEL_RE.search(therm_output)
    limit_m = _THERM_LIMIT_RE.search(therm_output)
    level = int(level_m.group(1)) if level_m else 0
    limit = int(limit_m.group(1)) if limit_m else 100
    if level == 0 and limit >= 100:
        return "nominal"
    if limit >= 80 and level <= 1:
        return "fair"
    if limit >= 50:
        return "serious"
    return "critical"


def parse_low_power_mode(pmset_output: str) -> bool:
    """Return True when macOS Low Power Mode is active in ``pmset -g``."""
    match = _LOW_POWER_RE.search(pmset_output)
    return bool(match and int(match.group(1)) != 0)


def sha256_file(path: Path) -> str | None:
    """Return hex SHA-256 of an executable/file on disk, or None if unreadable."""
    try:
        if not path.is_file():
            return None
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def detect_build_metadata(
    cmd: str | None = None,
    *,
    build_profile: str | None = None,
    opt_flags: str | None = None,
) -> dict[str, Any]:
    """Capture executable digest, inferred build profile, and optimization flags."""
    meta: dict[str, Any] = {}
    resolved: Path | None = None
    if cmd:
        try:
            argv = shlex.split(cmd)
        except ValueError:
            argv = []
        if argv:
            candidate = Path(argv[0])
            if candidate.is_file():
                resolved = candidate.resolve()
            else:
                found = shutil.which(argv[0])
                if found:
                    resolved = Path(found).resolve()
    if resolved is not None:
        meta["binary_path"] = str(resolved)
        digest = sha256_file(resolved)
        if digest is not None:
            meta["binary_sha256"] = digest
        if build_profile is None:
            parts = {p.lower() for p in resolved.parts}
            if "release" in parts:
                build_profile = "release"
            elif "sweep" in parts:
                build_profile = "sweep"
            elif "ci" in parts:
                build_profile = "ci"
            elif "debug" in parts:
                build_profile = "debug"
            else:
                build_profile = "external"
    if build_profile is not None:
        meta["profile"] = build_profile
    flags = opt_flags if opt_flags is not None else os.environ.get("RUSTFLAGS", "").strip()
    if flags:
        meta["opt_flags"] = flags
    return meta


def idle_sample():
    """Between-process macOS load snapshot. Do not record names or command lines."""
    if sys.platform != "darwin":
        return {}
    state: dict[str, Any] = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "load1": os.getloadavg()[0],
    }
    try:
        readings = subprocess.check_output(["ps", "-A", "-o", "pcpu="], text=True, timeout=3)
        cpu = [float(x) for x in readings.split()]
        total_cpu_pct = round(sum(cpu), 1)
        state["cpu_core_percent"] = total_cpu_pct
        state["busiest_process_percent"] = max(cpu) if cpu else 0.0
        ncpu = max(1, os.cpu_count() or 1)
        state["cpu_idle_percent"] = round(max(0.0, min(100.0, 100.0 - (total_cpu_pct / ncpu))), 2)
        gpu = subprocess.check_output(["ioreg", "-r", "-c", "IOAccelerator", "-d", "1"],
                                      text=True, errors="replace", timeout=3)
        utilization = re.findall(r'"Device Utilization %"=(\d+)', gpu)
        if utilization:
            state["gpu_percent"] = max(map(int, utilization))
        state["pressure_level"] = int(subprocess.check_output(
            ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], timeout=3))
        try:
            therm = subprocess.check_output(["pmset", "-g", "therm"], text=True, timeout=3)
            state["thermal_state"] = parse_thermal_state(therm)
        except (OSError, subprocess.SubprocessError):
            state["thermal_state"] = "unknown"
        try:
            pm = subprocess.check_output(["pmset", "-g"], text=True, timeout=3)
            state["low_power_mode"] = parse_low_power_mode(pm)
        except (OSError, subprocess.SubprocessError):
            state["low_power_mode"] = False
    except (OSError, ValueError, subprocess.SubprocessError):
        state["incomplete"] = True
    return state


def host_ready(sample):
    """Require complete, plausible telemetry at the end of the settling window."""
    if not isinstance(sample, dict) or sample.get("incomplete"):
        return False
    cpu, gpu = sample.get("cpu_core_percent"), sample.get("gpu_percent")
    pressure = sample.get("pressure_level")
    return (type(cpu) in (int, float) and 0 <= cpu <= 250
            and type(gpu) in (int, float) and 0 <= gpu <= 30
            and type(pressure) is int and pressure == 1)


def strict_quiet_ready(sample) -> bool:
    """Strict ``--require-quiet`` gate: CPU idle >= 90%, GPU <= 10%, thermal nominal, LPM off."""
    if not isinstance(sample, dict) or sample.get("incomplete"):
        return False
    idle = sample.get("cpu_idle_percent")
    gpu = sample.get("gpu_percent")
    pressure = sample.get("pressure_level")
    thermal = sample.get("thermal_state")
    lpm = sample.get("low_power_mode")
    return (
        type(idle) in (int, float) and idle >= 90.0
        and type(gpu) in (int, float) and 0 <= gpu <= 10
        and type(pressure) is int and pressure == 1
        and thermal == "nominal"
        and lpm is False
    )


def abba_schedule(pairs: int) -> list[str]:
    """Return interleaved ``A, B, B, A`` execution schedule for ``pairs`` blocks."""
    if pairs < 1:
        raise ValueError("pairs must be >= 1")
    order: list[str] = []
    for _ in range(pairs):
        order.extend(["A", "B", "B", "A"])
    return order


def normalize_trace(data: dict[str, Any]) -> dict[str, Any]:
    """Validate an inference JSON result, retaining only public benchmark data."""
    if not isinstance(data, dict):
        raise ValueError("expected one JSON object")
    trace = {}
    for kind in ("prompt", "generated"):
        key = f"{kind}_token_ids"
        ids = data.get(key)
        count = data.get(f"{kind}_tokens")
        if (not isinstance(ids, list) or not ids or type(count) is not int
                or len(ids) != count
                or any(type(i) is not int or not 0 <= i < 2**32 for i in ids)):
            raise ValueError(f"missing, empty or inconsistent {key}")
        trace[key] = ids
        trace[f"{kind}_tokens"] = count
    for key in ("model", "engine_build"):
        if not isinstance(data.get(key), str) or not data[key].strip():
            raise ValueError(f"missing {key}")
        trace[key] = data[key]
    settings = data.get("settings")
    if (not isinstance(settings, dict)
            or type(settings.get("temperature")) not in (float, int)
            or settings["temperature"] != 0):
        raise ValueError("exact parity requires greedy generation")
    for key in ("top_p", "min_p", "frequency_penalty", "presence_penalty", "repetition_penalty"):
        value = settings.get(key)
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError(f"missing or invalid {key}")
    if (not 0 <= settings["top_p"] <= 1 or not 0 <= settings["min_p"] <= 1
            or settings["repetition_penalty"] <= 0
            or type(settings.get("top_k")) is not int or settings["top_k"] < 0):
        raise ValueError("invalid sampling settings")
    stops = settings.get("stop_tokens")
    if not isinstance(stops, list) or any(type(i) is not int or not 0 <= i < 2**32 for i in stops):
        raise ValueError("missing or invalid stop token IDs")
    settings = {**settings, "stop_tokens": sorted(set(stops))}
    limit = settings.get("max_new_tokens")
    reason = data.get("stopped_by")
    count = trace["generated_tokens"]
    if (type(limit) is not int or count > limit or reason not in ("length", "eos")
            or (reason == "length" and count != limit) or (reason == "eos" and not stops)):
        raise ValueError("incomplete or interrupted generation")
    if "snapshot_sha256" in data:
        revision = data["snapshot_sha256"]
        if (not isinstance(revision, str) or len(revision) != 64
                or any(c not in "0123456789abcdef" for c in revision)):
            raise ValueError("invalid snapshot digest")
        trace["snapshot_sha256"] = revision
    trace.update(settings=settings, stopped_by=reason)
    for key in ("seconds", "time_to_first_token_seconds", "model_load_seconds"):
        value = data.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid timing for {key}")
        trace[key] = value
    _validate_json_value(trace)
    return trace


def _thread_cpu_ns() -> int:
    if hasattr(time, "CLOCK_THREAD_CPUTIME_ID"):
        return time.clock_gettime_ns(time.CLOCK_THREAD_CPUTIME_ID)
    return time.process_time_ns()


def run_timed_command(cmd: str) -> dict[str, Any]:
    argv = shlex.split(cmd)
    if not argv:
        raise ValueError("benchmark command must not be empty")
    use_macos_time = sys.platform == "darwin" and os.access("/usr/bin/time", os.X_OK)
    exec_argv = ["/usr/bin/time", "-l", *argv] if use_macos_time else argv

    ru_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    thread_before = _thread_cpu_ns()
    swap_before = read_swap_used_bytes()
    t0 = time.perf_counter_ns()
    proc = subprocess.run(
        exec_argv,
        shell=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE if use_macos_time else None,
        check=True,
        env=scrub_child_env(),
    )
    elapsed = (time.perf_counter_ns() - t0) / 1e6
    thread_after = _thread_cpu_ns()
    ru_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    swap_after = read_swap_used_bytes()

    process_cpu_ms = max(
        0.0,
        ((ru_after.ru_utime - ru_before.ru_utime) + (ru_after.ru_stime - ru_before.ru_stime))
        * 1000.0,
    )
    thread_cpu_ms = max(0.0, (thread_after - thread_before) / 1e6)
    swap_delta_bytes = (
        max(0, swap_after - swap_before)
        if swap_before is not None and swap_after is not None
        else 0
    )
    phys_footprint_bytes = (
        parse_peak_footprint_bytes(proc.stderr.decode("utf-8", errors="replace"))
        if use_macos_time and proc.stderr is not None
        else None
    )

    row: dict[str, Any] = {
        "elapsed_ms": elapsed,
        "process_cpu_ms": round(process_cpu_ms, 6),
        "thread_cpu_ms": round(thread_cpu_ms, 6),
        "swap_delta_bytes": swap_delta_bytes,
        "trace": normalize_trace(json.loads(proc.stdout)),
    }
    if phys_footprint_bytes is not None:
        row["phys_footprint_bytes"] = phys_footprint_bytes
    return row


def snapshot_identity(root):
    """Identify the local text checkpoint outside measured process time."""
    if not root.is_dir():
        raise ValueError("--snapshot needs a local model directory")
    hashes = {}
    candidates = set(root.iterdir())
    for subdir in ("tokenizer-compat", "chat_templates"):
        directory = root / subdir
        if directory.is_dir():
            candidates.update(directory.iterdir())
    # macOS writes AppleDouble metadata alongside assets on exFAT volumes.
    # An explicitly indexed file is still included below.
    candidates = {p for p in candidates if not p.name.startswith("._")}
    for index in root.glob("*.safetensors.index.json"):
        if index.name.startswith("._"):
            continue
        data = json.loads(index.read_text(encoding="utf-8"))
        mapping = data.get("weight_map") if isinstance(data, dict) else None
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError(f"invalid weight map in {index}")
        if not all(isinstance(v, str) for v in mapping.values()):
            raise ValueError(f"invalid shard name in {index}")
        for name in set(mapping.values()):
            if (not name or Path(name).is_absolute() or ".." in Path(name).parts
                    or not name.endswith(".safetensors") or not (root / name).is_file()):
                raise ValueError(f"missing or invalid shard {name!r} in {index}")
            candidates.add(root / name)
    for file in sorted(candidates):
        if file.suffix not in {".json", ".bin", ".safetensors", ".model", ".txt", ".jinja", ".gguf"}:
            continue
        if not file.is_file():
            continue
        digest = hashlib.sha256()
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                digest.update(chunk)
        hashes[file.relative_to(root).as_posix()] = digest.hexdigest()
    if not any(name.endswith((".safetensors", ".bin", ".gguf")) for name in hashes):
        raise ValueError("no weights found in snapshot")
    if not any(prefix + name in hashes for prefix in ("", "tokenizer-compat/")
               for name in ("tokenizer.json", "tokenizer.model", "vocab.json")):
        raise ValueError("no tokenizer found in snapshot")
    return compute_digest(hashes)


def partial_checkpoint_path(out_path: Path) -> Path:
    """Return the round-checkpoint path ``<out>.partial.json`` for ``out_path``."""
    return Path(f"{out_path}.partial.json")


def build_resume_fingerprint(
    cmd_a: str,
    cmd_b: str,
    pairs: int,
    snapshot_sha: str | None,
    require_quiet: bool,
    hardware: dict[str, Any],
    build_info: dict[str, Any],
) -> dict[str, Any]:
    """Build strict compatibility fingerprint validated before resuming partial rounds."""
    return {
        "system": hardware.get("system"),
        "release": hardware.get("release"),
        "machine": hardware.get("machine"),
        "cpu_brand": hardware.get("cpu_brand"),
        "python": hardware.get("python"),
        "cmd_a": cmd_a,
        "cmd_b": cmd_b,
        "pairs": pairs,
        "snapshot_sha256": snapshot_sha,
        "require_quiet": require_quiet,
        "build": build_info,
    }


def save_partial_checkpoint(
    path: Path,
    fingerprint: dict[str, Any],
    trials: list[dict[str, Any]],
) -> None:
    """Atomically write completed warm-ups / ABBA rounds to ``<out>.partial.json``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    completed_rounds = max(0, (len(trials) - 2) // 4)
    payload = {
        "schema": PARTIAL_CHECKPOINT_SCHEMA,
        "fingerprint": fingerprint,
        "completed_rounds": completed_rounds,
        "trials": trials,
    }
    tmp = Path(f"{path}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_partial_checkpoint(
    path: Path,
    expected_fingerprint: dict[str, Any],
) -> list[dict[str, Any]]:
    """Load and validate ``<out>.partial.json`` against ``expected_fingerprint``."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != PARTIAL_CHECKPOINT_SCHEMA:
        raise ValueError(f"invalid partial checkpoint schema in {path}")
    if data.get("fingerprint") != expected_fingerprint:
        raise ValueError(
            f"resume checkpoint {path} does not match current platform/toolchain/binary/command fingerprint"
        )
    trials = data.get("trials")
    if not isinstance(trials, list):
        raise ValueError(f"invalid trials list in partial checkpoint {path}")
    if len(trials) not in (0, 2) and (len(trials) < 2 or (len(trials) - 2) % 4 != 0):
        raise ValueError(f"partial checkpoint {path} has misaligned trial count {len(trials)}")
    return trials


def _wait_for_host_sample(
    *,
    require_quiet: bool,
    quiet_timeout_s: float = 60.0,
) -> dict[str, Any]:
    samples = []
    if require_quiet:
        deadline = time.monotonic() + max(1.25, quiet_timeout_s)
        while True:
            time.sleep(1.25)
            state = idle_sample()
            samples.append(state)
            if strict_quiet_ready(state):
                break
            if time.monotonic() >= deadline:
                raise ValueError(
                    f"host did not meet --require-quiet within {quiet_timeout_s:.1f}s: {state}"
                )
    else:
        for _ in range(5):
            time.sleep(1.25)
            state = idle_sample()
            samples.append(state)
            if host_ready(state):
                break
    return {"host_samples": samples, "settle_seconds": 1.25 * len(samples)}


def collect(
    a: str,
    b: str,
    pairs: int,
    snapshot: Path | None = None,
    *,
    sample_load: bool = False,
    require_quiet: bool = False,
    quiet_timeout_s: float = 60.0,
    checkpoint_path: Path | None = None,
    resume: bool = False,
    hardware: dict[str, Any] | None = None,
    build_info: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    schedule = abba_schedule(pairs)
    full_slots = ["A", "B", *schedule]
    commands = {"A": a, "B": b}
    # Keep warm-up outputs for parity checking but exclude their timings.
    before = snapshot_identity(snapshot) if snapshot else None
    hw = hardware if hardware is not None else detect_hardware_info()
    binfo = build_info if build_info is not None else {}
    fingerprint = (
        build_resume_fingerprint(a, b, pairs, before, require_quiet, hw, binfo)
        if checkpoint_path is not None
        else None
    )

    trials: list[dict[str, Any]] = []
    if resume and checkpoint_path is not None and checkpoint_path.is_file():
        assert fingerprint is not None
        trials = load_partial_checkpoint(checkpoint_path, fingerprint)
        if len(trials) > len(full_slots):
            raise ValueError("partial checkpoint contains more trials than requested pairs")

    for idx in range(len(trials), len(full_slots)):
        slot = full_slots[idx]
        # Allow a fresh driver utilization sample after the previous process exits.
        context: dict[str, Any] = {}
        if sample_load or require_quiet:
            context = _wait_for_host_sample(
                require_quiet=require_quiet,
                quiet_timeout_s=quiet_timeout_s,
            )
        trials.append({"slot": slot, **context, **run_timed_command(commands[slot])})
        if checkpoint_path is not None and fingerprint is not None:
            done = len(trials)
            if done == 2 or (done > 2 and (done - 2) % 4 == 0):
                save_partial_checkpoint(checkpoint_path, fingerprint, trials)

    if snapshot:
        for row in trials:
            if Path(row["trace"]["model"]).resolve() != snapshot.resolve():
                raise ValueError("command used a different model than --snapshot")
            row["trace"]["snapshot_sha256"] = before
        if before != snapshot_identity(snapshot):
            raise ValueError("checkpoint contents changed during collection")
    return trials


def paired_interval(a, b):
    """Exact two-sided sign interval for the median paired block speedup."""
    if len(a) != len(b) or not a or len(a) % 2:
        raise ValueError("expected two readings per side per block")
    ratios = [(a[i] + a[i + 1]) / (b[i] + b[i + 1]) for i in range(0, len(a), 2)]
    if any(not math.isfinite(r) or r <= 0 for r in ratios):
        raise ValueError("invalid block ratio")
    ordered = sorted(ratios)
    n = len(ratios)
    # Choose the tightest symmetric ranks with each binomial tail <= 2.5%.
    tail = 0
    interval = None
    for rank in range(n // 2):
        tail += math.comb(n, rank)
        if 40 * tail > (1 << n):
            break
        interval = [ordered[rank], ordered[-1 - rank]]
    return {"block_ratios": ratios, "median": percentile(ratios, 0.5), "ci95": interval}


def _check_matching_trace(data: dict[str, Any], prev: dict[str, Any], slot: str) -> None:
    """Validate a repeat trial trace against the normalized warm-up trace without copying."""
    if not isinstance(data, dict):
        raise ValueError("expected one JSON object")
    for k, v in prev.items():
        if k.endswith("seconds"):
            continue
        if k == "settings":
            settings = data.get("settings")
            if not isinstance(settings, dict) or len(settings) != len(v):
                raise ValueError(f"non-deterministic output or configuration for {slot}")
            for sk, sv in v.items():
                if sk == "stop_tokens":
                    stops = settings.get("stop_tokens")
                    if (
                        not isinstance(stops, list)
                        or any(type(i) is not int or not 0 <= i < 2**32 for i in stops)
                    ):
                        raise ValueError("missing or invalid stop token IDs")
                    if len(stops) == len(sv):
                        if stops != sv and set(stops) != set(sv):
                            raise ValueError(f"non-deterministic output or configuration for {slot}")
                    elif set(stops) != set(sv):
                        raise ValueError(f"non-deterministic output or configuration for {slot}")
                elif sk not in settings or settings[sk] != sv or isinstance(settings[sk], bool) != isinstance(sv, bool):
                    raise ValueError(f"non-deterministic output or configuration for {slot}")
        elif k in ("prompt_token_ids", "generated_token_ids"):
            ids = data.get(k)
            if not isinstance(ids, list) or ids != v or any(type(i) is not int for i in ids):
                raise ValueError(f"non-deterministic output or configuration for {slot}")
        elif k not in data or data[k] != v or isinstance(data[k], bool) != isinstance(v, bool):
            raise ValueError(f"non-deterministic output or configuration for {slot}")
    if "snapshot_sha256" in data and "snapshot_sha256" not in prev:
        raise ValueError(f"non-deterministic output or configuration for {slot}")
    for key in ("seconds", "time_to_first_token_seconds", "model_load_seconds"):
        value = data.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid timing for {key}")


def score_trials(name, trials, min_speedup, **kwargs):
    if len(trials) < 6 or (len(trials) - 2) % 4:
        raise ValueError("expected two warm-ups and complete ABBA blocks")
    schedule = abba_schedule((len(trials) - 2) // 4)
    times = {"A": [], "B": []}
    identities = {}
    hashes = {}
    for i, (slot, row) in enumerate(zip(["A", "B", *schedule], trials)):
        if row["slot"] != slot:
            raise ValueError("invalid trial order")
        elapsed = row["elapsed_ms"]
        if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("invalid trial duration")
        prev = identities.get(slot)
        if prev is None:
            trace = normalize_trace(row["trace"])
            identities[slot] = trace
            hashes[slot] = compute_digest({"ids": trace["generated_token_ids"]})
        else:
            _check_matching_trace(row["trace"], prev, slot)
        if i >= 2:
            times[slot].append(elapsed)
    if identities["A"].get("snapshot_sha256") != identities["B"].get("snapshot_sha256"):
        raise ValueError("different snapshot digests")
    for key in ("model", "prompt_token_ids", "settings", "stopped_by"):
        if identities["A"][key] != identities["B"][key]:
            raise ValueError(f"mismatched {key}")
    return build_receipt(name, times["A"], times["B"], schedule, hashes["A"],
                         hashes["B"], min_speedup, trials=trials, **kwargs)


def _summarize_trial_resources(trials: list[dict[str, Any]], slot: str) -> dict[str, Any]:
    """Summarize process/thread CPU time, Mach phys_footprint, and swap delta for one side."""
    rows = [r for r in trials[2:] if r.get("slot") == slot]
    out: dict[str, Any] = {}
    p_cpu = [r["process_cpu_ms"] for r in rows if type(r.get("process_cpu_ms")) in (int, float)]
    t_cpu = [r["thread_cpu_ms"] for r in rows if type(r.get("thread_cpu_ms")) in (int, float)]
    phys = [r["phys_footprint_bytes"] for r in rows if type(r.get("phys_footprint_bytes")) is int]
    swap = [r["swap_delta_bytes"] for r in rows if type(r.get("swap_delta_bytes")) is int]
    if p_cpu:
        out["median_process_cpu_ms"] = round(percentile(p_cpu, 0.5), 6)
    if t_cpu:
        out["median_thread_cpu_ms"] = round(percentile(t_cpu, 0.5), 6)
    if phys:
        out["peak_phys_footprint_bytes"] = max(phys)
    if swap:
        out["max_swap_delta_bytes"] = max(swap)
    return out


def build_receipt(
    name: str,
    baseline_ms: list[float],
    candidate_ms: list[float],
    schedule: list[str],
    baseline_token_sha256: str,
    candidate_token_sha256: str,
    min_speedup: float = 1.0,
    git_sha: str | None = None,
    hardware: dict[str, Any] | None = None,
    trials: list[dict[str, Any]] | None = None,
    build_info: dict[str, Any] | None = None,
    require_quiet: bool = False,
) -> dict[str, Any]:
    """Summarize measurements. Manual imports cannot qualify for publication."""
    if (
        not math.isfinite(min_speedup)
        or min_speedup <= 0
        or any(not math.isfinite(t) or t <= 0 for t in baseline_ms)
        or any(not math.isfinite(t) or t <= 0 for t in candidate_ms)
    ):
        raise ValueError("all timing samples must be strictly positive")

    base_stats = summarize_samples(baseline_ms)
    cand_stats = summarize_samples(candidate_ms)
    speedup = base_stats["median_ms"] / cand_stats["median_ms"]
    parity_ok = (
        bool(baseline_token_sha256)
        and baseline_token_sha256 == candidate_token_sha256
    )
    paired = paired_interval(baseline_ms, candidate_ms) if trials is not None else None
    passed = bool(parity_ok and speedup >= min_speedup and paired and paired["ci95"]
                  and paired["ci95"][0] >= min_speedup)

    if hardware is None:
        hardware = detect_hardware_info()
    if trials and (
        require_quiet
        or hardware.get("system") == "Darwin"
        or any("host_samples" in t for t in trials)
    ):
        # Preserve the entire schedule for diagnosis. Never cherry-pick quiet trials.
        gate = strict_quiet_ready if require_quiet else host_ready
        for trial in trials:
            samples = trial.get("host_samples")
            if not isinstance(samples, list) or not samples or not gate(samples[-1]):
                passed = False
                break

    baseline_obj: dict[str, Any] = {
        "samples_ms": [round(x, 6) for x in baseline_ms],
        "summary": base_stats,
        "token_sha256": baseline_token_sha256,
    }
    candidate_obj: dict[str, Any] = {
        "samples_ms": [round(x, 6) for x in candidate_ms],
        "summary": cand_stats,
        "token_sha256": candidate_token_sha256,
    }
    comparison_obj: dict[str, Any] = {
        "speedup_ratio": round(speedup, 6),
        "paired_wall": paired,
        "min_speedup_required": min_speedup,
        "token_sha256_parity": parity_ok,
        "passed": passed,
    }
    if trials is not None:
        res_a = _summarize_trial_resources(trials, "A")
        res_b = _summarize_trial_resources(trials, "B")
        if res_a:
            baseline_obj["resources"] = res_a
        if res_b:
            candidate_obj["resources"] = res_b
        if (
            res_a.get("median_process_cpu_ms", 0) > 0
            and res_b.get("median_process_cpu_ms", 0) > 0
        ):
            comparison_obj["process_cpu_speedup_ratio"] = round(
                res_a["median_process_cpu_ms"] / res_b["median_process_cpu_ms"], 6
            )

    body: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "name": name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha if git_sha is not None else detect_git_sha(),
        "hardware": hardware,
        "schedule": schedule,
        "baseline": baseline_obj,
        "candidate": candidate_obj,
        "comparison": comparison_obj,
    }
    if build_info:
        body["build"] = build_info
    if require_quiet:
        body["require_quiet"] = True
    body["source"] = "measured" if trials is not None else "imported"
    if trials is not None:
        body["trials"] = trials
        for phase in ("time_to_first_token_seconds", "seconds", "model_load_seconds"):
            side_a: list[float] = []
            side_b: list[float] = []
            positive = True
            for row in trials[2:]:
                val = row["trace"][phase]
                if val <= 0:
                    positive = False
                    break
                if row["slot"] == "A":
                    side_a.append(val)
                else:
                    side_b.append(val)
            body["comparison"][phase] = (
                paired_interval(side_a, side_b) if positive and side_a and side_b else None
            )

    body["receipt_sha256"] = compute_digest(body)
    return body


def verify_receipt(receipt: dict[str, Any]) -> bool:
    """Verify tamper-evident SHA-256 digest of a previously written receipt."""
    expected = receipt.get("receipt_sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        return False
    digest = hashlib.sha256()
    _update_canonical_json(digest.update, receipt, skip_key="receipt_sha256")
    return digest.hexdigest() == expected


def qualifies(receipt):
    """Recompute all derived fields. Integrity alone cannot establish parity."""
    try:
        if (not verify_receipt(receipt) or receipt["schema"] != RECEIPT_SCHEMA
                or receipt.get("source") != "measured"
                or len(receipt["trials"]) < 26
                or not receipt["trials"][0]["trace"].get("snapshot_sha256")
                or receipt["comparison"]["min_speedup_required"] < 1.0):
            return False
        rebuilt = score_trials(
            receipt["name"],
            receipt["trials"],
            receipt["comparison"]["min_speedup_required"],
            git_sha=receipt["git_sha"],
            hardware=receipt["hardware"],
            build_info=receipt.get("build"),
            require_quiet=bool(receipt.get("require_quiet", False)),
        )
        return rebuilt["comparison"]["passed"] and all(
            rebuilt[k] == receipt[k] for k in ("schedule", "baseline", "candidate", "comparison")
        )
    except (ValueError, KeyError, TypeError, AttributeError, ArithmeticError):
        return False


def parse_float_list(raw: str) -> list[float]:
    return [float(part.strip()) for part in raw.split(",") if part.strip()]


def run_self_test() -> int:
    """Deterministic self-test covering ABBA order, stats, parity, and tamper detection."""
    sched = abba_schedule(2)
    assert sched == ["A", "B", "B", "A", "A", "B", "B", "A"], sched

    tok_sha = hashlib.sha256(b"token-stream-v1").hexdigest()
    receipt = build_receipt(
        name="self_test_abba",
        baseline_ms=[20.0, 20.4, 19.6, 20.2],
        candidate_ms=[10.0, 10.2, 9.8, 10.1],
        schedule=sched,
        baseline_token_sha256=tok_sha,
        candidate_token_sha256=tok_sha,
        min_speedup=1.5,
        git_sha="0000000000000000000000000000000000000000",
        hardware={"system": "TestOS", "machine": "arm64"},
    )
    assert receipt["comparison"]["token_sha256_parity"] is True
    assert receipt["comparison"]["passed"] is False  # manual samples
    assert 1.9 < receipt["comparison"]["speedup_ratio"] < 2.1
    assert verify_receipt(receipt) is True

    # Tamper detection: modifying speedup must invalidate digest.
    tampered = json.loads(json.dumps(receipt))
    tampered["comparison"]["speedup_ratio"] = 99.0
    assert verify_receipt(tampered) is False

    # Token parity failure must mark passed=False even when faster.
    bad_parity = build_receipt(
        name="self_test_parity_fail",
        baseline_ms=[20.0, 20.0],
        candidate_ms=[5.0, 5.0],
        schedule=["A", "B", "B", "A"],
        baseline_token_sha256="aaa",
        candidate_token_sha256="bbb",
        git_sha="0000000000000000000000000000000000000000",
        hardware={"system": "TestOS", "machine": "arm64"},
    )
    assert bad_parity["comparison"]["token_sha256_parity"] is False
    assert bad_parity["comparison"]["passed"] is False
    assert verify_receipt(bad_parity) is True

    # IQR check on known sequence [1, 2, 3, 4]
    stats = summarize_samples([1.0, 2.0, 3.0, 4.0])
    assert abs(stats["median_ms"] - 2.5) < 1e-9
    assert abs(stats["iqr_ms"] - 1.5) < 1e-9

    # Child env scrubbing removes secret vars while keeping trace flag.
    scrubbed = scrub_child_env({
        "PATH": "/usr/bin",
        "HF_TOKEN": "hf_secret",
        "PMETAL_API_KEY": "pk_secret",
        "AWS_SECRET_ACCESS_KEY": "aws_secret",
        "OPENAI_API_KEY": "sk-secret",
        "ANTHROPIC_API_KEY": "sk-ant-secret",
        "APPLE_ID_PASSWORD": "pw",
        "TERM": "xterm-256color",
    })
    assert scrubbed == {
        "PATH": "/usr/bin",
        "TERM": "xterm-256color",
        "PMETAL_RECEIPT_TRACE": "1",
    }, scrubbed

    # HMAC-SHA256 sign/verify + tamper detection.
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        key_file = Path(tmp) / "hmac.key"
        key_file.write_bytes(b"test-signing-key-material")
        payload_bytes = canonical_json_bytes(receipt)
        sig = sign_receipt_bytes(payload_bytes, key_file, "hmac-sha256")
        assert verify_receipt_signature(payload_bytes, sig, key_file) is True
        assert verify_receipt_signature(payload_bytes + b" ", sig, key_file) is False

        # Telemetry parsers: swap, Mach phys_footprint, thermal, low-power mode, quiet gate.
        assert parse_swap_used_bytes("total = 7168.00M  used = 512.00M  free = 6656.00M") == 512 * 1024 * 1024
        assert parse_peak_footprint_bytes("    12345678  peak memory footprint\n") == 12345678
        assert parse_thermal_state("Note: No thermal warning level has been recorded") == "nominal"
        assert parse_thermal_state("CPU_Speed_Limit = 70\nThermal_Level = 2") == "serious"
        assert parse_low_power_mode(" lowpowermode 0\n") is False
        assert parse_low_power_mode(" lowpowermode 1\n") is True
        quiet_ok = {
            "cpu_idle_percent": 94.5,
            "gpu_percent": 4,
            "pressure_level": 1,
            "thermal_state": "nominal",
            "low_power_mode": False,
        }
        assert strict_quiet_ready(quiet_ok) is True
        assert strict_quiet_ready({**quiet_ok, "cpu_idle_percent": 89.9}) is False
        assert strict_quiet_ready({**quiet_ok, "gpu_percent": 11}) is False
        assert strict_quiet_ready({**quiet_ok, "thermal_state": "fair"}) is False
        assert strict_quiet_ready({**quiet_ok, "low_power_mode": True}) is False

        # Partial checkpoint save/load + fingerprint mismatch rejection.
        ckpt = partial_checkpoint_path(Path(tmp) / "out.json")
        fp = build_resume_fingerprint("a", "b", 2, None, True, {"system": "Darwin"}, {"profile": "release"})
        save_partial_checkpoint(ckpt, fp, [{"slot": "A"}, {"slot": "B"}])
        assert len(load_partial_checkpoint(ckpt, fp)) == 2
        try:
            load_partial_checkpoint(ckpt, {**fp, "cmd_b": "changed"})
            raise AssertionError("expected resume mismatch error")
        except ValueError:
            pass

    print("perf_receipt.py self-test OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate or verify SHA-256 ABBA benchmark receipts."
    )
    parser.add_argument("--self-test", action="store_true", help="Run built-in tests.")
    parser.add_argument("--verify", type=Path, help="Verify digest of an existing receipt JSON.")
    parser.add_argument("--snapshot", type=Path, help="Fingerprint local weights and tokenizer for qualification.")
    parser.add_argument("--qualify", type=Path, help="Require a measured v3 pass and recompute scores.")
    parser.add_argument("--sign-key", type=Path, help="Private/HMAC key file for signing or verifying.")
    parser.add_argument("--sig-scheme", choices=("hmac-sha256", "ed25519"), default="hmac-sha256",
                        help="Signature scheme when using --sign-key.")
    parser.add_argument("--sig-out", type=Path, help="Write detached signature to this path.")
    parser.add_argument("--verify-sig", type=Path, help="Verify detached signature file alongside --verify/--qualify.")
    parser.add_argument("--name", default="benchmark", help="Benchmark name.")
    parser.add_argument("--pairs", type=int, default=6, help="Number of ABBA blocks.")
    parser.add_argument("--cmd-a", help="Baseline command to run for A slots.")
    parser.add_argument("--cmd-b", help="Candidate command to run for B slots.")
    parser.add_argument("--baseline-ms", help="Comma-separated baseline timings in ms.")
    parser.add_argument("--candidate-ms", help="Comma-separated candidate timings in ms.")
    parser.add_argument("--baseline-sha", default="", help="Baseline token_sha256.")
    parser.add_argument("--candidate-sha", default="", help="Candidate token_sha256.")
    parser.add_argument("--min-speedup", type=float, default=1.0, help="Required speedup ratio.")
    parser.add_argument("--require-quiet", action="store_true",
                        help="Gate each trial on CPU idle >= 90%%, GPU <= 10%%, thermal nominal, Low Power Mode off.")
    parser.add_argument("--quiet-timeout", type=float, default=60.0,
                        help="Max seconds to wait per trial when --require-quiet is active.")
    parser.add_argument("--resume", action="store_true",
                        help="Resume interrupted ABBA rounds from <out>.partial.json after verifying platform/binary digest.")
    parser.add_argument("--build-profile", default=None,
                        help="Override stamped build profile (e.g. release, sweep, ci, debug).")
    parser.add_argument("--opt-flags", default=None,
                        help="Stamp compiler optimization flags into the sealed payload.")
    parser.add_argument("--out", type=Path, help="Write JSON receipt to this path.")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.verify or args.qualify:
        if args.verify and args.qualify:
            parser.error("choose one of --verify and --qualify")
        if args.verify_sig and not args.sign_key:
            parser.error("--verify-sig requires --sign-key")
        try:
            path = args.verify or args.qualify
            reader = gzip.open if path.suffix == ".gz" else open
            with reader(path, "rt", encoding="utf-8") as stream:
                data = json.load(stream)
            ok = isinstance(data, dict) and (qualifies(data) if args.qualify else verify_receipt(data))
            if ok and args.verify_sig:
                sig_text = args.verify_sig.read_text(encoding="utf-8")
                ok = verify_receipt_signature(canonical_json_bytes(data), sig_text, args.sign_key)
        except (OSError, EOFError, ValueError, TypeError, RecursionError, zlib.error, subprocess.SubprocessError):
            ok = False
        if args.qualify:
            print("PASS" if ok else "UNQUALIFIED")
        else:
            print("VALID" if ok else "INVALID")
        return 0 if ok else 1
    try:
        if args.cmd_a and args.cmd_b:
            hw = detect_hardware_info()
            build_info = {
                "baseline": detect_build_metadata(
                    args.cmd_a, build_profile=args.build_profile, opt_flags=args.opt_flags
                ),
                "candidate": detect_build_metadata(
                    args.cmd_b, build_profile=args.build_profile, opt_flags=args.opt_flags
                ),
            }
            if args.resume and args.out is None:
                parser.error("--resume requires --out to locate <out>.partial.json")
            ckpt_path = partial_checkpoint_path(args.out) if args.out is not None else None
            trials = collect(
                args.cmd_a,
                args.cmd_b,
                args.pairs,
                args.snapshot,
                sample_load=sys.platform == "darwin" or args.require_quiet,
                require_quiet=args.require_quiet,
                quiet_timeout_s=args.quiet_timeout,
                checkpoint_path=ckpt_path,
                resume=args.resume,
                hardware=hw,
                build_info=build_info,
            )
            receipt = score_trials(
                args.name,
                trials,
                args.min_speedup,
                hardware=hw,
                build_info=build_info,
                require_quiet=args.require_quiet,
            )
            if ckpt_path is not None and ckpt_path.is_file():
                ckpt_path.unlink()
        elif args.baseline_ms and args.candidate_ms:
            build_info = (
                detect_build_metadata(build_profile=args.build_profile, opt_flags=args.opt_flags)
                if (args.build_profile or args.opt_flags)
                else None
            )
            receipt = build_receipt(
                args.name,
                parse_float_list(args.baseline_ms),
                parse_float_list(args.candidate_ms),
                [],
                args.baseline_sha,
                args.candidate_sha,
                args.min_speedup,
                build_info=build_info,
                require_quiet=args.require_quiet,
            )
        else:
            parser.error("provide two commands or two timing series")
        signature: str | None = None
        if args.sign_key:
            signature = sign_receipt_bytes(canonical_json_bytes(receipt), args.sign_key, args.sig_scheme)
    except (OSError, ValueError, subprocess.CalledProcessError, ArithmeticError) as exc:
        parser.error(str(exc))
    rendered = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        writer = gzip.open if args.out.suffix == ".gz" else open
        with writer(args.out, "wt", encoding="utf-8") as stream:
            stream.write(rendered)
        if signature is not None:
            sig_path = args.sig_out or Path(str(args.out) + ".sig")
            sig_path.write_text(signature + "\n", encoding="utf-8")
    else:
        sys.stdout.write(rendered)
        if signature is not None and args.sig_out is not None:
            args.sig_out.write_text(signature + "\n", encoding="utf-8")
    return 0 if receipt["comparison"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
