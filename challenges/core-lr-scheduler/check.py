"""Verify LR scheduler math parity and score reachable LLVM IR work units."""

from collections import deque
import json
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path.cwd().resolve()
LR_MATH_PATH = ROOT / "crates" / "pmetal-core" / "src" / "lr_math.rs"
PROBE_PATH = ROOT / "challenges" / "core-lr-scheduler" / "probe.rs"

ENTRYPOINTS = (
    "pmetal_bench_lr_at_step",
    "pmetal_bench_warmup_steps_for_ratio",
)

DEFINE_RE = re.compile(r"^define\b[^@]*@([\"A-Za-z0-9_.$\\]+)\s*\(")
CALL_RE = re.compile(r"\b(?:call|invoke)\b[^@]*@([\"A-Za-z0-9_.$\\]+)\s*\(")
FREM_RE = re.compile(r"\bfrem\b")

# Non-trivial LLVM math intrinsics and libm calls carry deterministic costs
# so avoiding expensive transcendental calls is reflected in the score.
INTRINSIC_COST = {
    "llvm.pow.f64": 24,
    "llvm.pow.f32": 24,
    "llvm.powi.f64.i32": 16,
    "llvm.powi.f32.i32": 16,
    "llvm.cos.f64": 20,
    "llvm.sin.f64": 20,
    "llvm.sqrt.f64": 8,
    "llvm.exp2.f64": 16,
    "llvm.log2.f64": 16,
    "llvm.ceil.f64": 4,
    "llvm.floor.f64": 4,
    "pow": 24,
    "cos": 20,
    "sin": 20,
    "sqrt": 8,
    "fmod": 12,
    "ceil": 4,
    "floor": 4,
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
            if FREM_RE.search(line):
                total += 12
                continue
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
#[path = {json.dumps(str(LR_MATH_PATH))}]
mod lr_math;

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_warmup_steps_for_ratio(total_steps: usize, ratio: f64) -> usize {{
    lr_math::warmup_steps_for_ratio(total_steps, ratio)
}}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn pmetal_bench_lr_at_step(
    base_lr: f64,
    min_lr: f64,
    total_steps: usize,
    warmup_steps: usize,
    kind: u8,
    num_restarts: usize,
    stable_ratio: f64,
    wsd_decay: u8,
    polynomial_power: f64,
    step: usize,
) -> f64 {{
    let kind = match kind {{
        0 => lr_math::LrKind::Constant,
        1 => lr_math::LrKind::Linear,
        2 => lr_math::LrKind::Cosine,
        3 => lr_math::LrKind::CosineWithRestarts,
        4 => lr_math::LrKind::Polynomial,
        _ => lr_math::LrKind::Wsd,
    }};
    let wsd_decay = match wsd_decay {{
        0 => lr_math::WsdDecayKind::Linear,
        1 => lr_math::WsdDecayKind::Cosine,
        _ => lr_math::WsdDecayKind::OneMinusSqrt,
    }};
    let params = lr_math::ScheduleParams {{
        base_lr,
        min_lr,
        total_steps,
        warmup_steps,
        kind,
        num_restarts,
        stable_ratio,
        wsd_decay,
        polynomial_power,
    }};
    lr_math::lr_at_step(&params, step)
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
