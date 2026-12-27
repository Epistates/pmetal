"""Verify GGUF K-quant decoders bit-exactness and score reachable LLVM IR work units."""

from collections import deque
import json
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path.cwd().resolve()
DEQUANT_PATH = ROOT / "crates" / "pmetal-gguf" / "src" / "k_quant_dequant.rs"
PROBE_PATH = ROOT / "challenges" / "gguf-kquant-codec" / "probe.rs"

ENTRYPOINTS = (
    "pmetal_bench_f16_to_f32",
    "pmetal_bench_get_scale_min_k4",
    "pmetal_bench_dequantize_q2_k",
    "pmetal_bench_dequantize_q3_k",
    "pmetal_bench_dequantize_q4_k",
    "pmetal_bench_dequantize_q5_k",
    "pmetal_bench_dequantize_q6_k",
    "pmetal_bench_dequantize_q8_k",
)

DEFINE_RE = re.compile(r"^define\b[^@]*@([\"A-Za-z0-9_.$\\]+)\s*\(")
CALL_RE = re.compile(r"\b(?:call|invoke)\b[^@]*@([\"A-Za-z0-9_.$\\]+)\s*\(")

# Non-trivial external LLVM math intrinsics carry a deterministic cost penalty
# so replacing libm/powi calls with LUTs or branchless math is properly scored.
INTRINSIC_COST = {
    "llvm.powi.f32.i32": 16,
    "llvm.powi.f64.i32": 16,
    "llvm.pow.f32": 24,
    "llvm.pow.f64": 24,
    "llvm.exp2.f32": 16,
    "llvm.log2.f32": 16,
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
                # Disallow hiding computation behind opaque external symbols.
                if callee.startswith("core::") or callee.startswith("_RN"):
                    total += 8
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
    subprocess.run([str(binary)], check=True)

    wrapper = tmp / "wrapper.rs"
    ir_out = tmp / "wrapper.ll"
    wrapper.write_text(
        f"""
#[allow(dead_code)]
#[path = {json.dumps(str(DEQUANT_PATH))}]
mod k_quant_dequant;

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_f16_to_f32(bits: u16) -> f32 {{
    k_quant_dequant::f16_to_f32(bits)
}}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_get_scale_min_k4(
    j: usize,
    q: &[u8; k_quant_dequant::K_SCALE_SIZE],
) -> u16 {{
    let (sc, m) = k_quant_dequant::get_scale_min_k4(j, q);
    u16::from(sc) | (u16::from(m) << 8)
}}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_dequantize_q2_k(
    block: &[u8; 84],
    y: &mut [f32; k_quant_dequant::QK_K],
) {{
    k_quant_dequant::dequantize_block_q2_k(block, y);
}}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_dequantize_q3_k(
    block: &[u8; 110],
    y: &mut [f32; k_quant_dequant::QK_K],
) {{
    k_quant_dequant::dequantize_block_q3_k(block, y);
}}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_dequantize_q4_k(
    block: &[u8; 144],
    y: &mut [f32; k_quant_dequant::QK_K],
) {{
    k_quant_dequant::dequantize_block_q4_k(block, y);
}}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_dequantize_q5_k(
    block: &[u8; 176],
    y: &mut [f32; k_quant_dequant::QK_K],
) {{
    k_quant_dequant::dequantize_block_q5_k(block, y);
}}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_dequantize_q6_k(
    block: &[u8; 210],
    y: &mut [f32; k_quant_dequant::QK_K],
) {{
    k_quant_dequant::dequantize_block_q6_k(block, y);
}}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_dequantize_q8_k(
    block: &[u8; 292],
    y: &mut [f32; k_quant_dequant::QK_K],
) {{
    k_quant_dequant::dequantize_block_q8_k(block, y);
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
    score = score_ir(ir_out.read_text(encoding="utf-8"))
    print(json.dumps({"score": score}, separators=(",", ":")))
