"""Verify KV cache budget reference parity and score reachable LLVM IR work units."""

from collections import deque
import json
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path.cwd().resolve()
BUDGET_PATH = ROOT / "crates" / "pmetal-models" / "src" / "cache_budget.rs"
PROBE_PATH = ROOT / "challenges" / "models-cache-policy" / "probe.rs"

ENTRYPOINTS = (
    "pmetal_bench_kv_memory_footprint",
    "pmetal_bench_select_cache_mode",
    "pmetal_bench_context_that_fits",
    "pmetal_bench_estimate_weight_from_params",
    "pmetal_bench_estimate_local_weights",
    "pmetal_bench_sanitize_mode",
    "pmetal_bench_turboquant_row_bytes",
    "pmetal_bench_default_context_tokens",
)

DEFINE_RE = re.compile(r"^define\b[^@]*@([\"A-Za-z0-9_.$\\]+)\s*\(")
CALL_RE = re.compile(r"\b(?:call|invoke)\b[^@]*@([\"A-Za-z0-9_.$\\]+)\s*\(")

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
    probe_out = subprocess.run([str(binary)], check=True, stdout=subprocess.PIPE, text=True)
    alloc_bytes = int(probe_out.stdout.strip())

    wrapper = tmp / "wrapper.rs"
    ir_out = tmp / "wrapper.ll"
    wrapper.write_text(
        f"""
#[allow(dead_code)]
#[path = {json.dumps(str(BUDGET_PATH))}]
mod cache_budget;

use cache_budget::{{
    CacheBudgetConfig, CacheModeRequestSpec, CacheModeSourceSpec, CacheModeSpec,
    KvShapeSpec, TurboQuantPresetSpec, TurboQuantTensorSpec,
}};

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_kv_memory_footprint(
    num_layers: usize,
    max_seq_len: usize,
    num_kv_heads: usize,
    head_dim: usize,
    value_head_dim: usize,
    scalar_bytes: usize,
    bits: u8,
    group_size: usize,
) -> usize {{
    let mode = if bits == 0 {{
        CacheModeSpec::Standard
    }} else {{
        CacheModeSpec::Quantized {{ bits, group_size }}
    }};
    let cfg = CacheBudgetConfig {{
        num_layers,
        max_seq_len,
        num_kv_heads,
        head_dim,
        value_head_dim,
        scalar_bytes,
        mode,
        layer_windows: &[],
        layer_shapes: &[],
    }};
    cache_budget::kv_memory_footprint(&cfg)
}}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_select_cache_mode(
    num_layers: usize,
    max_seq_len: usize,
    num_kv_heads: usize,
    head_dim: usize,
    weight_bytes: u64,
    working_set_bytes: u64,
    kv_quant: u8,
    no_kv_quant: bool,
    preset: u8,
) -> u64 {{
    let cfg = CacheBudgetConfig {{
        num_layers,
        max_seq_len,
        num_kv_heads,
        head_dim,
        value_head_dim: head_dim,
        scalar_bytes: 2,
        mode: CacheModeSpec::Standard,
        layer_windows: &[],
        layer_shapes: &[],
    }};
    let req = CacheModeRequestSpec {{
        kv_quant: if kv_quant == 255 {{ None }} else {{ Some(kv_quant) }},
        kv_k_bits: None,
        kv_v_bits: None,
        kv_group_size: 64,
        kv_turboquant: false,
        kv_turboquant_preset: match preset {{
            1 => Some(TurboQuantPresetSpec::Q2_5),
            2 => Some(TurboQuantPresetSpec::Q3_5),
            _ => None,
        }},
        no_kv_quant,
        fp8: false,
    }};
    let sel = cache_budget::select_cache_mode_with_working_set(
        &cfg,
        weight_bytes,
        req,
        if working_set_bytes == 0 {{ None }} else {{ Some(working_set_bytes) }},
    );
    let src = match sel.source {{
        CacheModeSourceSpec::ForcedFp16 => 0u64,
        CacheModeSourceSpec::Explicit => 1u64,
        CacheModeSourceSpec::AutoFp16 => 2u64,
        CacheModeSourceSpec::AutoQ8 => 3u64,
    }};
    sel.estimated_dense_kv_bytes ^ (src << 60)
}}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_context_that_fits(
    full_layers: u64,
    window_layers: u64,
    window: u32,
    elements_per_token: u64,
    free: u64,
    sequences: usize,
) -> usize {{
    let kv = KvShapeSpec {{
        full_layers,
        window_layers,
        window,
        elements_per_token,
        global_elements_per_token: None,
    }};
    cache_budget::context_that_fits(&kv, free, sequences)
}}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_estimate_weight_from_params(param_count: usize, fp8: bool) -> u64 {{
    cache_budget::estimate_weight_bytes_from_param_count(param_count, fp8)
}}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_estimate_local_weights(
    on_disk_bytes: u64,
    fp8: bool,
    static_fp8: bool,
) -> u64 {{
    cache_budget::estimate_local_model_weight_bytes(on_disk_bytes, fp8, static_fp8)
}}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_sanitize_mode(
    key_head_dim: usize,
    value_head_dim: usize,
    key_bits: u8,
    value_bits: u8,
    group_size: usize,
) -> usize {{
    let mode = CacheModeSpec::AsymmetricQuantized {{
        key_bits,
        value_bits,
        group_size,
    }};
    match cache_budget::sanitize_cache_mode_for_dims(key_head_dim, value_head_dim, mode) {{
        CacheModeSpec::AsymmetricQuantized {{ group_size, .. }} => group_size,
        _ => 0,
    }}
}}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_turboquant_row_bytes(
    dim: usize,
    regular_bits: u8,
    outlier_bits: u8,
    outlier_count: usize,
) -> usize {{
    let cfg = if outlier_count == 0 {{
        TurboQuantTensorSpec::Uniform {{ bits: regular_bits }}
    }} else {{
        TurboQuantTensorSpec::Mixed {{
            regular_bits,
            outlier_bits,
            outlier_count,
        }}
    }};
    cache_budget::turboquant_row_bytes(cfg, dim)
}}

#[unsafe(no_mangle)]
pub extern "C" fn pmetal_bench_default_context_tokens(
    context_window: usize,
    has_ctx: bool,
    memory_cap: usize,
    has_cap: bool,
) -> usize {{
    cache_budget::default_context_tokens(
        has_ctx.then_some(context_window),
        has_cap.then_some(memory_cap),
    )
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
