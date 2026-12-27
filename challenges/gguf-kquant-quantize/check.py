"""Verify the K-quant block quantizers and score quality, IR work and allocations."""

from collections import deque
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path.cwd().resolve()
SOLUTION_PATH = ROOT / "crates" / "pmetal-gguf" / "src" / "k_quant_quantize.rs"
PROBE_PATH = ROOT / "challenges" / "gguf-kquant-quantize" / "probe.rs"
SEEDS = (11, 23, 37, 53)

ENTRYPOINTS = (
    "pmetal_bench_quantize_q2_k",
    "pmetal_bench_quantize_q3_k",
    "pmetal_bench_quantize_q4_k",
    "pmetal_bench_quantize_q5_k",
    "pmetal_bench_quantize_q6_k",
    "pmetal_bench_quantize_q8_k",
)

DEFINE_RE = re.compile(r"^define\b[^@]*@([\"A-Za-z0-9_.$\\]+)\s*\(")
CALL_RE = re.compile(r"\b(?:call|invoke)\b[^@]*@([\"A-Za-z0-9_.$\\]+)\s*\(")

# Non-trivial external LLVM math intrinsics carry a deterministic cost penalty
# so replacing libm calls with LUTs or branchless math is properly scored.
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
                # Disallow hiding computation behind opaque external symbols.
                if callee.startswith("core::") or callee.startswith("_RN"):
                    total += 8
                    continue
                raise RuntimeError(f"disallowed external call in {name}: @{callee}")
            total += 1
    return total


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


WRAPPER = """
#[allow(dead_code)]
#[path = {path}]
mod k_quant_quantize;

const QK_K: usize = 256;

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_quantize_q2_k(
    x: &[f32; QK_K],
    qw: Option<&[f32; QK_K]>,
    out: &mut [u8; 84],
) {{
    k_quant_quantize::quantize_q2_k(x, qw.map(|w| &w[..]), out);
}}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_quantize_q3_k(
    x: &[f32; QK_K],
    qw: Option<&[f32; QK_K]>,
    out: &mut [u8; 110],
) {{
    k_quant_quantize::quantize_q3_k(x, qw.map(|w| &w[..]), out);
}}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_quantize_q4_k(
    x: &[f32; QK_K],
    qw: Option<&[f32; QK_K]>,
    out: &mut [u8; 144],
) {{
    k_quant_quantize::quantize_q4_k(x, qw.map(|w| &w[..]), out);
}}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_quantize_q5_k(
    x: &[f32; QK_K],
    qw: Option<&[f32; QK_K]>,
    out: &mut [u8; 176],
) {{
    k_quant_quantize::quantize_q5_k(x, qw.map(|w| &w[..]), out);
}}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_quantize_q6_k(
    x: &[f32; QK_K],
    qw: Option<&[f32; QK_K]>,
    out: &mut [u8; 210],
) {{
    k_quant_quantize::quantize_q6_k(x, qw.map(|w| &w[..]), out);
}}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_quantize_q8_k(x: &[f32; QK_K], out: &mut [u8; 292]) {{
    k_quant_quantize::quantize_q8_k(x, out);
}}
"""


with tempfile.TemporaryDirectory() as directory:
    tmp = Path(directory)
    binary = tmp / "probe"
    subprocess.run(
        ["rustc", "--edition=2024", "-O", str(PROBE_PATH), "-o", str(binary)],
        check=True,
    )
    runs = {}
    for seed in SEEDS:
        out = subprocess.run(
            [str(binary), str(seed)], check=True, stdout=subprocess.PIPE, text=True
        )
        runs[seed] = json.loads(out.stdout)

    wrapper = tmp / "wrapper.rs"
    ir_out = tmp / "wrapper.ll"
    wrapper.write_text(WRAPPER.format(path=json.dumps(str(SOLUTION_PATH))), encoding="utf-8")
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
    rustc_version = subprocess.run(
        ["rustc", "--version"], check=True, stdout=subprocess.PIPE, text=True
    ).stdout.strip()

samples = [
    {
        "seed": seed,
        "metrics": {
            "weighted_mse": runs[seed]["weighted_mse"],
            "ir_work_units": ir_work_units,
            "alloc_bytes": runs[seed]["alloc_bytes"],
        },
    }
    for seed in SEEDS
]
receipt = {
    "schema": "pmetal.challenge_receipt.v1",
    "challenge": "gguf-kquant-quantize",
    "subject": {"kind": "project", "id": "pmetal-gguf", "revision": "0.10.0"},
    "solution": "crates/pmetal-gguf/src/k_quant_quantize.rs",
    "solution_sha256": sha256(SOLUTION_PATH),
    "probe_sha256": sha256(PROBE_PATH),
    "rustc": rustc_version,
    "ir_work_units": ir_work_units,
    "seeds": {
        str(seed): {
            "weighted_mse": runs[seed]["weighted_mse"],
            "alloc_bytes": runs[seed]["alloc_bytes"],
            "formats": runs[seed]["formats"],
            "digest": runs[seed]["digest"],
            "f16_cases": runs[seed]["f16_cases"],
            "blocks": runs[seed]["blocks"],
        }
        for seed in SEEDS
    },
}
print(
    json.dumps(
        {"samples": samples, "receipt": json.dumps(receipt, separators=(",", ":"))},
        separators=(",", ":"),
    )
)
