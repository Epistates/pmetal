"""Verify pure-std tiling math parity and score reachable LLVM IR work units and allocations."""

from collections import deque
import json
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path.cwd().resolve()
TILING_MATH_PATH = ROOT / "crates" / "pmetal-image" / "src" / "tiling_math.rs"
PROBE_PATH = ROOT / "challenges" / "image-bicubic-tiling" / "probe.rs"

ENTRYPOINTS = (
    "pmetal_bench_tile_positions",
    "pmetal_bench_pad_to_min_tile_rgb",
    "pmetal_bench_bicubic_resize_rgb",
    "pmetal_bench_boundary_aware_window",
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
    "llvm.sin.v2f32": 48,
    "llvm.sin.v4f32": 96,
    "llvm.sin.v2f64": 48,
    "llvm.sin.v4f64": 96,
    "llvm.cos.f32": 24,
    "llvm.cos.f64": 24,
    "llvm.cos.v2f32": 48,
    "llvm.cos.v4f32": 96,
    "llvm.cos.v2f64": 48,
    "llvm.cos.v4f64": 96,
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
                if callee.startswith(("core::", "_RN", "_RI")):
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
use std::borrow::Cow;

#[allow(dead_code)]
#[path = {json.dumps(str(TILING_MATH_PATH))}]
mod tiling_math;

#[allow(improper_ctypes_definitions)]
#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_tile_positions(
    length: usize,
    tile: usize,
    stride: usize,
    out: &mut Vec<usize>,
) {{
    *out = tiling_math::tile_positions(length, tile, stride);
}}

#[allow(improper_ctypes_definitions)]
#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_pad_to_min_tile_rgb<'a>(
    rgb: &'a [f32],
    height: usize,
    width: usize,
    min_tile: usize,
    out: &mut Cow<'a, [f32]>,
) -> (usize, usize) {{
    let (padded, ph, pw) = tiling_math::pad_to_min_tile_rgb(rgb, height, width, min_tile);
    *out = padded;
    (ph, pw)
}}

#[allow(improper_ctypes_definitions)]
#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_bicubic_resize_rgb(
    src: &[f32],
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
    out: &mut Vec<f32>,
) {{
    *out = tiling_math::bicubic_resize_channels_f32_seq::<3>(src, src_h, src_w, dst_h, dst_w);
}}

#[allow(improper_ctypes_definitions)]
#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_boundary_aware_window(
    height: usize,
    width: usize,
    top: bool,
    bottom: bool,
    left: bool,
    right: bool,
    out: &mut Vec<f32>,
) {{
    *out = tiling_math::boundary_aware_window(height, width, top, bottom, left, right);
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
