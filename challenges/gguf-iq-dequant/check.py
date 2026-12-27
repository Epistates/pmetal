"""Verify GGUF IQ block decoders bit-exactness and score reachable LLVM IR work units."""

from collections import deque
import json
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path.cwd().resolve()
SRC = ROOT / "crates" / "pmetal-gguf" / "src"
DEQUANT_PATH = SRC / "iq_dequant.rs"
GRIDS_PATH = SRC / "iq_grids.rs"
PROBE_PATH = ROOT / "challenges" / "gguf-iq-dequant" / "probe.rs"

# (entrypoint suffix, block bytes, output elements)
DECODERS = (
    ("iq4_nl", 18, 32),
    ("iq4_xs", 136, 256),
    ("iq2_xxs", 66, 256),
    ("iq2_xs", 74, 256),
    ("iq2_s", 82, 256),
    ("iq3_xxs", 98, 256),
    ("iq3_s", 110, 256),
    ("iq1_s", 50, 256),
    ("iq1_m", 56, 256),
)

ENTRYPOINTS = tuple(f"pmetal_bench_dequantize_{name}" for name, _, _ in DECODERS)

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
                # Allow libm pow/exp/log symbols with penalty so callers can't hide cost.
                if callee in ("pow", "powf", "exp", "expf", "log", "logf"):
                    total += 24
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
    probe_out = subprocess.run([str(binary)], check=True, stdout=subprocess.PIPE, text=True)
    alloc_bytes = int(probe_out.stdout.strip().splitlines()[-1])

    wrapper = tmp / "wrapper.rs"
    ir_out = tmp / "wrapper.ll"
    parts = [
        f"""
#[allow(dead_code)]
#[path = {json.dumps(str(GRIDS_PATH))}]
mod iq_grids;

#[allow(dead_code)]
#[path = {json.dumps(str(DEQUANT_PATH))}]
mod iq_dequant;
"""
    ]
    for name, block_bytes, elements in DECODERS:
        parts.append(
            f"""
#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_dequantize_{name}(block: &[u8; {block_bytes}], y: &mut [f32; {elements}]) {{
    iq_dequant::dequantize_block_{name}(block, y);
}}
"""
        )
    wrapper.write_text("".join(parts), encoding="utf-8")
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
