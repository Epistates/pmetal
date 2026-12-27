"""Verify exact reasoning-splitter routing and score heap bytes plus reachable LLVM IR work units."""

from collections import deque
import json
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path.cwd().resolve()
SOLUTION_PATH = ROOT / "crates" / "pmetal-data" / "src" / "reasoning_state.rs"
PROBE_PATH = ROOT / "challenges" / "data-reasoning-stream" / "probe.rs"

ENTRYPOINTS = (
    "pmetal_bench_reasoning_route",
    "pmetal_bench_reasoning_prime",
)

# The core must stay pure safe `std`: no unsafe code, no allocator or
# environment tricks, no out-of-tree source.
FORBIDDEN = (
    (re.compile(r"\bunsafe\b"), "unsafe"),
    (re.compile(r"global_allocator"), "#[global_allocator]"),
    (re.compile(r"\bextern\s+crate\b"), "extern crate"),
    (re.compile(r"\binclude(_str|_bytes)?\s*!"), "include!"),
    (re.compile(r"\b(asm|global_asm)\s*!"), "inline assembly"),
    (re.compile(r"#\s*!?\s*\[\s*path\b"), "#[path]"),
    (re.compile(r"\bstd\s*::\s*(fs|env|process|net|thread)\b"), "std I/O / process"),
    (re.compile(r"\bthread_local\s*!"), "thread_local!"),
    (re.compile(r"\bstatic\s+mut\b"), "static mut"),
)

DEFINE_RE = re.compile(r"^define\b[^@]*@([\"A-Za-z0-9_.$\\]+)\s*\(")
CALL_RE = re.compile(r"\b(?:call|invoke)\b[^@]*@([\"A-Za-z0-9_.$\\]+)\s*\(")

IGNORED_INTRINSIC_PREFIXES = (
    "llvm.lifetime.",
    "llvm.dbg.",
    "llvm.experimental.noalias.",
    "llvm.assume",
)

# Out-of-module calls that are allowed, each charged a flat penalty so that
# hiding work behind them is never free.
EXTERNAL_COST = 8
ALLOWED_EXTERNALS = {
    "__rust_alloc",
    "__rust_alloc_zeroed",
    "__rust_realloc",
    "__rust_dealloc",
    "__rust_no_alloc_shim_is_unstable_v2",
    "memcmp",
    "bcmp",
    "memcpy",
    "memmove",
    "memset",
}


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
            if m:
                callee = m.group(1).strip('"')
                if any(callee.startswith(p) for p in IGNORED_INTRINSIC_PREFIXES):
                    continue
                if callee in funcs:
                    if callee not in visited:
                        queue.append(callee)
                    total += 1
                    continue
                if callee.startswith("llvm."):
                    total += 1
                    continue
                if (
                    callee in ALLOWED_EXTERNALS
                    or callee.startswith("_ZN")
                    or callee.startswith("_RN")
                    or callee.startswith("core::")
                    or callee.startswith("alloc::")
                ):
                    total += EXTERNAL_COST
                    continue
                raise RuntimeError(f"disallowed external call in {name}: @{callee}")
            total += 1
    return total


source = SOLUTION_PATH.read_text(encoding="utf-8")
for pattern, label in FORBIDDEN:
    if pattern.search(source):
        raise SystemExit(f"reasoning_state.rs must not use {label}")

with tempfile.TemporaryDirectory() as directory:
    tmp = Path(directory)
    binary = tmp / "probe"
    subprocess.run(
        ["rustc", "--edition=2024", "-O", str(PROBE_PATH), "-o", str(binary)],
        check=True,
    )
    probe_out = subprocess.run([str(binary)], check=True, stdout=subprocess.PIPE, text=True)
    alloc_bytes = int(probe_out.stdout.strip())

    wrapper = tmp / "wrapper.rs"
    ir_out = tmp / "wrapper.ll"
    wrapper.write_text(
        f"""
#![allow(improper_ctypes_definitions)]

#[allow(dead_code)]
#[path = {json.dumps(str(SOLUTION_PATH))}]
mod reasoning_state;

use reasoning_state::{{ReasoningSplitter, Route}};

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_reasoning_route(s: &mut ReasoningSplitter, token: u32) -> u8 {{
    match s.route(token) {{
        Route::Reasoning => 0,
        Route::Answer => 1,
        Route::Markup => 2,
    }}
}}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_reasoning_prime(s: &mut ReasoningSplitter, prompt: &[u32; 64]) {{
    s.prime(prompt);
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
            {"metrics": {"alloc_bytes": alloc_bytes, "ir_work_units": ir_work_units}},
            separators=(",", ":"),
        )
    )
