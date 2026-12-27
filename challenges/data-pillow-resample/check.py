"""Verify bit-exact Pillow/torchvision RGB8 resampling and score IR work and heap bytes."""

from collections import deque
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path.cwd().resolve()
KERNEL_PATH = ROOT / "crates" / "pmetal-data" / "src" / "pillow_kernel.rs"
PROBE_PATH = ROOT / "challenges" / "data-pillow-resample" / "probe.rs"

ENTRYPOINTS = (
    "pmetal_bench_pillow_resize",
    "pmetal_bench_torchvision_resize",
)

DEFINE_RE = re.compile(r"^define\b[^@]*@([\"A-Za-z0-9_.$\\]+)\s*\(")
CALL_RE = re.compile(r"\b(?:call|invoke)\b[^@]*@([\"A-Za-z0-9_.$\\]+)\s*\(")

INTRINSIC_COST = {
    "llvm.sin.f64": 24,
    "llvm.cos.f64": 24,
    "llvm.pow.f64": 24,
    "llvm.exp.f64": 16,
    "llvm.log.f64": 16,
    "llvm.sqrt.f64": 4,
}
IGNORED_INTRINSIC_PREFIXES = (
    "llvm.lifetime.",
    "llvm.dbg.",
    "llvm.experimental.noalias.",
    "llvm.assume",
)
# Allocator shims, panics and libm entry points a pure-std kernel may reach.
ALLOWED_EXTERNAL = {
    "__rust_alloc": 8,
    "__rust_alloc_zeroed": 8,
    "__rust_dealloc": 8,
    "__rust_realloc": 8,
    "__rust_no_alloc_shim_is_unstable_v2": 1,
    "sin": 24,
    "cos": 24,
    "memcpy": 4,
    "memmove": 4,
    "memset": 4,
    "bzero": 4,
}

# The kernel must stay pure `std`: no crates, no unsafe, no inline assembly.
FORBIDDEN_SOURCE = (
    (re.compile(r"\bunsafe\b"), "unsafe code"),
    (re.compile(r"\bextern\s+crate\b"), "extern crate"),
    (re.compile(r"\basm!|\bglobal_asm!"), "inline assembly"),
    (re.compile(r"#\s*\[\s*path\b"), "#[path] module redirection"),
    (re.compile(r"\binclude(_str|_bytes)?!"), "include! macros"),
)
USE_ROOT_RE = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?use\s+(?:::)?([A-Za-z_][A-Za-z0-9_]*)", re.M)
# Mangled (legacy `_ZN` or v0 `_R`) references into `core::` / `alloc::`:
# panic and capacity-overflow handlers.
CORE_ALLOC_RE = re.compile(r"^(?:_ZN|_R).*?(?:4core|5alloc)\d")
# Allocator shims under v0 mangling: `_RNvCs..._7___rustc35___rust_alloc`.
RUSTC_SHIM_RE = re.compile(r"7___rustc\d+_?_(__rust_[a-z_0-9]+)$")
ALLOWED_USE_ROOTS = {"std", "core", "alloc", "self", "super"}


def check_source_is_pure_std(text: str) -> None:
    code = "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("//")
    )
    for pattern, label in FORBIDDEN_SOURCE:
        if pattern.search(code):
            raise RuntimeError(f"pillow_kernel.rs must not contain {label}")
    for root in USE_ROOT_RE.findall(code):
        if root not in ALLOWED_USE_ROOTS:
            raise RuntimeError(f"pillow_kernel.rs imports non-std path `{root}`")
    if re.search(r"\b(?:image|rayon|serde|crate)::", code):
        raise RuntimeError("pillow_kernel.rs must not reference external crates")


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
        for line in funcs[name]:
            if "asm " in line or "asm sideeffect" in line:
                raise RuntimeError(f"inline assembly disallowed in {name}: {line}")
            m = CALL_RE.search(line)
            if not m:
                total += 1
                continue
            callee = m.group(1).strip('"')
            if any(callee.startswith(p) for p in IGNORED_INTRINSIC_PREFIXES):
                continue
            if callee in funcs:
                if callee not in visited:
                    queue.append(callee)
                total += 1
            elif callee in INTRINSIC_COST:
                total += INTRINSIC_COST[callee]
            elif callee.startswith("llvm."):
                total += 1
            elif callee in ALLOWED_EXTERNAL:
                total += ALLOWED_EXTERNAL[callee]
            elif (shim := RUSTC_SHIM_RE.search(callee)) and shim.group(1) in ALLOWED_EXTERNAL:
                total += ALLOWED_EXTERNAL[shim.group(1)]
            elif CORE_ALLOC_RE.search(callee):
                total += 8
            else:
                raise RuntimeError(f"disallowed external call in {name}: @{callee}")
    return total


WRAPPER = """
#![allow(dead_code)]
#[path = {kernel}]
mod pillow_kernel;
use pillow_kernel::ResampleFilter;

fn filter_of(code: u8) -> ResampleFilter {{
    match code {{
        1 => ResampleFilter::Lanczos,
        2 => ResampleFilter::Bilinear,
        _ => ResampleFilter::Bicubic,
    }}
}}

#[unsafe(no_mangle)]
pub fn pmetal_bench_pillow_resize(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    out_w: usize,
    out_h: usize,
    filter: u8,
) -> Vec<u8> {{
    pillow_kernel::resize_rgb8_slice(src, src_w, src_h, out_w, out_h, filter_of(filter))
}}

#[unsafe(no_mangle)]
pub fn pmetal_bench_torchvision_resize(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    out_w: usize,
    out_h: usize,
    filter: u8,
) -> Vec<u8> {{
    pillow_kernel::resize_rgb8_torchvision_slice(src, src_w, src_h, out_w, out_h, filter_of(filter))
}}
"""

check_source_is_pure_std(KERNEL_PATH.read_text(encoding="utf-8"))

with tempfile.TemporaryDirectory() as directory:
    tmp = Path(directory)
    binary = tmp / "probe"
    subprocess.run(
        ["rustc", "--edition=2024", "-O", str(PROBE_PATH), "-o", str(binary)],
        check=True,
    )
    probe_run = subprocess.run(
        [str(binary)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    if probe_run.returncode != 0:
        sys.stderr.write(probe_run.stderr)
        sys.exit(probe_run.returncode)
    probe_out = probe_run
    alloc_bytes = int(probe_out.stdout.strip())

    wrapper = tmp / "wrapper.rs"
    ir_out = tmp / "wrapper.ll"
    wrapper.write_text(WRAPPER.format(kernel=json.dumps(str(KERNEL_PATH))), encoding="utf-8")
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
