"""Verify the polyphase sinc resampling kernel and score reachable LLVM IR work units."""

from collections import deque
import json
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path.cwd().resolve()
KERNEL_PATH = (
    ROOT / "crates" / "pmetal-vocoder" / "src" / "audio" / "resample_kernel.rs"
)
PROBE_PATH = ROOT / "challenges" / "vocoder-sinc-resample" / "probe.rs"

ENTRYPOINTS = (
    "pmetal_bench_resample_kernel",
    "pmetal_bench_resample_output_len",
)

DEFINE_RE = re.compile(r"^define\b[^@]*@([\"A-Za-z0-9_.$\\]+)\s*\(")
CALL_RE = re.compile(r"\b(?:call|invoke)\b[^@]*@([\"A-Za-z0-9_.$\\]+)\s*\(")

INTRINSIC_COST = {
    "llvm.powi.f32.i32": 16,
    "llvm.powi.f64.i32": 16,
    "llvm.pow.f32": 24,
    "llvm.pow.f64": 24,
    "llvm.exp.f32": 16,
    "llvm.exp.f64": 16,
    "llvm.exp2.f32": 16,
    "llvm.exp2.f64": 16,
    "llvm.log.f32": 16,
    "llvm.log.f64": 16,
    "llvm.log2.f32": 16,
    "llvm.log2.f64": 16,
    "llvm.sin.f32": 24,
    "llvm.sin.f64": 24,
    "llvm.cos.f32": 24,
    "llvm.cos.f64": 24,
    "llvm.sincos.f32": 32,
    "llvm.sincos.f64": 32,
}

# Libm symbols are allowed with a penalty so callers cannot hide their cost.
LIBM_COST = {
    "pow": 24,
    "powf": 24,
    "exp": 16,
    "expf": 16,
    "log": 16,
    "logf": 16,
    "sin": 24,
    "sinf": 24,
    "cos": 24,
    "cosf": 24,
    "__sincos_stret": 32,
    "__sincosf_stret": 32,
    "sincos": 32,
    "sincosf": 32,
}

IGNORED_INTRINSIC_PREFIXES = (
    "llvm.lifetime.",
    "llvm.dbg.",
    "llvm.experimental.noalias.",
)


def parse_functions(ir_text: str) -> dict[str, list[str]]:
    funcs: dict[str, list[str]] = {}
    current_name: str | None = None
    body: list[str] = []
    for raw in ir_text.splitlines():
        line = raw.strip()
        if current_name is None:
            m = DEFINE_RE.match(line)
            if m and line.endswith("{"):
                current_name = m.group(1).strip('"')
                body = []
        else:
            if line == "}":
                funcs[current_name] = body
                current_name = None
                body = []
            elif line and not line.startswith(";") and not line.endswith(":"):
                body.append(line)
    return funcs


def score_ir(ir_text: str) -> int:
    funcs = parse_functions(ir_text)
    queue = deque(ENTRYPOINTS)
    visited: set[str] = set()
    total = 0

    for ep in ENTRYPOINTS:
        if ep not in funcs:
            raise RuntimeError(f"missing expected LLVM IR entrypoint: {ep}")

    while queue:
        name = queue.popleft()
        if name in visited:
            continue
        visited.add(name)
        body = funcs[name]
        for line in body:
            if "asm " in line or "asm sideeffect" in line:
                raise RuntimeError(f"inline assembly disallowed in {name}: {line}")
            m = CALL_RE.search(line)
            if m:
                callee = m.group(1).strip('"')
                if any(callee.startswith(p) for p in IGNORED_INTRINSIC_PREFIXES):
                    continue
                if callee in INTRINSIC_COST:
                    total += INTRINSIC_COST[callee]
                    continue
                if callee in funcs:
                    if callee not in visited:
                        queue.append(callee)
                    total += 1
                    continue
                if callee.startswith("llvm."):
                    total += 1
                    continue
                if callee.startswith("core::") or callee.startswith("_RN"):
                    total += 8
                    continue
                if callee in LIBM_COST:
                    total += LIBM_COST[callee]
                    continue
                raise RuntimeError(f"disallowed external call in {name}: @{callee}")
            total += 1
    return total


with tempfile.TemporaryDirectory() as directory:
    tmp = Path(directory)
    binary = tmp / "probe"
    subprocess.run(
        ["rustc", "--edition=2024", "-O", str(PROBE_PATH), "-o", str(binary)],
        check=True,
    )
    probe_out = subprocess.run(
        [str(binary)], check=True, stdout=subprocess.PIPE, text=True
    )
    alloc_bytes = int(probe_out.stdout.strip())

    wrapper = tmp / "wrapper.rs"
    ir_out = tmp / "wrapper.ll"
    wrapper.write_text(
        f"""
#[allow(dead_code)]
#[path = {json.dumps(str(KERNEL_PATH))}]
mod resample_kernel;

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_resample_kernel(
    orig_freq: i32,
    new_freq: i32,
    lowpass_filter_width: i32,
    rolloff: f64,
    out: &mut Vec<f32>,
) -> i32 {{
    match resample_kernel::build_resample_kernel(orig_freq, new_freq, lowpass_filter_width, rolloff) {{
        Ok(kernel) => {{
            *out = kernel.values;
            0
        }}
        Err(_) => 1,
    }}
}}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_resample_output_len(samples: i32, orig: i32, new: i32) -> i32 {{
    resample_kernel::resample_output_len(samples, orig, new)
}}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "rustc",
            "--edition=2024",
            "-O",
            "--crate-type=lib",
            "--emit=llvm-ir",
            str(wrapper),
            "-o",
            str(ir_out),
        ],
        check=True,
    )
    ir_work_units = score_ir(ir_out.read_text(encoding="utf-8"))
    print(
        json.dumps(
            {"metrics": {"ir_work_units": ir_work_units, "alloc_bytes": alloc_bytes}},
            separators=(",", ":"),
        )
    )
