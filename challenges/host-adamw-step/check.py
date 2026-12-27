"""Verify bit-exact f32 host AdamW parity and score reachable LLVM IR work units."""

from collections import deque
import json
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path.cwd().resolve()
ADAMW_PATH = ROOT / "crates" / "pmetal-core" / "src" / "adamw.rs"
PROBE_PATH = ROOT / "challenges" / "host-adamw-step" / "probe.rs"

ENTRYPOINTS = (
    "pmetal_bench_adamw_scalars",
    "pmetal_bench_adamw_update",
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
    alloc_bytes = int(probe_out.stdout.strip())

    wrapper = tmp / "wrapper.rs"
    ir_out = tmp / "wrapper.ll"
    wrapper.write_text(
        f"""
#[allow(dead_code)]
#[path = {json.dumps(str(ADAMW_PATH))}]
mod adamw;

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_adamw_scalars(
    lr: f32,
    weight_decay: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    t: u64,
    out: &mut [f32; 7],
) {{
    let s = adamw::AdamWStepScalars::new(lr, weight_decay, beta1, beta2, eps, t);
    out[0] = s.decay;
    out[1] = s.one_minus_beta1;
    out[2] = s.beta2;
    out[3] = s.one_minus_beta2;
    out[4] = s.step_size;
    out[5] = s.bias_correction2_sqrt;
    out[6] = s.eps;
}}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_adamw_update(
    w: &mut [f32; 64],
    g: &[f32; 64],
    m: &mut [f32; 64],
    v: &mut [f32; 64],
    s: &adamw::AdamWStepScalars,
) {{
    adamw::adamw_update(w, g, m, v, s);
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
