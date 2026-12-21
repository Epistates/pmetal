"""The type stubs: current, accurate, checked by type checkers, documented.

* the committed stub is what ``stub.py`` writes from the compiled module;
* ``mypy --strict`` and ``pyright --strict`` accept a sample that uses the whole
  API, and mypy rejects each of the mistakes in ``negative_usage.py``;
* ``mypy.stubtest`` finds no disagreement between the stub and the module;
* every public symbol has a docstring, at runtime and in the stub.
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
import shutil
import subprocess
import sys
from pathlib import Path

import pmetal
import pytest
from pmetal import pmetal as native

CRATE = Path(__file__).resolve().parent.parent
STUB = CRATE / "py_src" / "pmetal" / "pmetal.pyi"
TYPING = CRATE / "tests" / "typing"


def run(*args: str, cwd: Path = CRATE) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=600, check=False)


needs_mypy = pytest.mark.skipif(importlib.util.find_spec("mypy") is None, reason="mypy not installed")


def test_the_committed_stub_is_what_the_generator_writes():
    result = run(sys.executable, "stub.py", "--check")
    assert result.returncode == 0, result.stderr


@needs_mypy
def test_mypy_strict_accepts_the_sample_and_the_package():
    result = run(
        sys.executable,
        "-m",
        "mypy",
        "--strict",
        "--warn-unused-ignores",
        str(TYPING / "sample_usage.py"),
        str(CRATE / "py_src" / "pmetal"),
    )
    assert result.returncode == 0, result.stdout + result.stderr


@needs_mypy
def test_mypy_rejects_each_mistake_in_the_negative_sample():
    # --warn-unused-ignores: a mistake the stubs let through leaves its ignore unused.
    result = run(sys.executable, "-m", "mypy", "--strict", "--warn-unused-ignores", str(TYPING / "negative_usage.py"))
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(shutil.which("pyright") is None, reason="pyright not installed")
def test_pyright_strict_accepts_the_sample():
    result = run("pyright", "--pythonpath", sys.executable, str(TYPING / "sample_usage.py"))
    assert result.returncode == 0, result.stdout + result.stderr


@needs_mypy
def test_stubtest_finds_no_disagreement_between_stub_and_module():
    result = run(
        sys.executable,
        "-m",
        "mypy.stubtest",
        "pmetal.pmetal",
        "--allowlist",
        str(CRATE / "stubtest_allowlist.txt"),
        "--ignore-unused-allowlist",
        cwd=CRATE.parent,
    )
    assert result.returncode == 0, result.stdout + result.stderr


# -- documentation ----------------------------------------------------------------------------------


def public_members():
    for name, obj in vars(native).items():
        if name.startswith("_") or inspect.ismodule(obj):
            continue
        yield name, obj


def test_every_public_symbol_has_a_runtime_docstring():
    missing = []
    for name, obj in public_members():
        if inspect.isclass(obj) or inspect.isroutine(obj):
            if not (obj.__doc__ or "").strip():
                missing.append(name)
        if inspect.isclass(obj) and obj.__module__ == "pmetal":
            for attr, member in vars(obj).items():
                if attr.startswith("_") or attr in {"errors"}:
                    continue
                if (
                    inspect.isroutine(member)
                    or isinstance(member, (property, staticmethod, classmethod))
                    or type(member).__name__ in {"getset_descriptor", "method_descriptor"}
                ):
                    doc = getattr(member, "__doc__", None) or getattr(
                        getattr(member, "__func__", None), "__doc__", None
                    )
                    if not (doc or "").strip():
                        missing.append(f"{name}.{attr}")
    # Enum members are documented by their class.
    missing = [m for m in missing if not m.startswith("ModelArchitecture.")]
    assert not missing, f"no docstring: {missing}"


def test_every_public_symbol_has_a_stub_docstring():
    tree = ast.parse(STUB.read_text())
    missing: list[str] = []

    def has_doc(body: list[ast.stmt]) -> bool:
        return (
            bool(body)
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        )

    def visit(body: list[ast.stmt], prefix: str, in_class: bool) -> None:
        for i, node in enumerate(body):
            if isinstance(node, ast.ClassDef):
                if not node.name.startswith("_") and not has_doc(node.body):
                    missing.append(prefix + node.name)
                # A TypedDict's keys are documented by the class that has them as attributes.
                is_typed_dict = any(getattr(b, "id", None) == "TypedDict" for b in node.bases)
                if not is_typed_dict and not node.name.startswith("_"):
                    visit(node.body, f"{prefix}{node.name}.", True)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                public = not node.name.startswith("_")
                if public and not has_doc(node.body):
                    missing.append(prefix + node.name)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and in_class:
                # An attribute is documented by the string literal after it.
                nxt = body[i + 1] if i + 1 < len(body) else None
                documented = isinstance(nxt, ast.Expr) and isinstance(nxt.value, ast.Constant)
                if not node.target.id.startswith("_") and not documented:
                    missing.append(prefix + node.target.id)

    visit(tree.body, "", False)
    # Enum members and the ModelArchitecture variants are documented by their class.
    missing = [m for m in missing if not m.startswith("ModelArchitecture.")]
    assert not missing, f"no stub docstring: {missing}"


def test_the_package_re_exports_every_public_name_of_the_module():
    """Nothing the module defines is unreachable from ``pmetal`` (except internals)."""
    internal = {"configure_metallib"}
    for name, _ in public_members():
        if name in internal:
            continue
        assert hasattr(pmetal, name), f"pmetal.{name} is not exported by the package"


def _rust_struct_fields(rs_path: Path, struct_name: str) -> set[str]:
    """Extract `pub <field>:` names from a Rust struct definition."""
    import re

    text = rs_path.read_text()
    match = re.search(rf"\bpub struct {re.escape(struct_name)}\s*\{{", text)
    assert match is not None, f"struct {struct_name} not found in {rs_path}"
    depth = 1
    pos = match.end()
    while pos < len(text) and depth > 0:
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
        pos += 1
    body = text[match.end() : pos - 1]
    return set(re.findall(r"^\s+pub ([a-z_][a-z0-9_]*)\s*:", body, flags=re.MULTILINE))


def test_fast_config_overrides_match_canonical_job_specs():
    """Ensure ``SFTConfig`` and ``GRPOConfig`` cannot drift from ``TrainSpec`` / ``GrpoSpec``."""
    import dataclasses

    from pmetal.fast import GRPOConfig, SFTConfig

    jobs_dir = CRATE.parent / "pmetal-core" / "src" / "jobs"
    train_fields = _rust_struct_fields(jobs_dir / "train.rs", "TrainSpec")
    grpo_fields = _rust_struct_fields(jobs_dir / "grpo.rs", "GrpoSpec")

    sft = SFTConfig(
        max_steps=10,
        max_seq_length=1024,
        seed=42,
        auto_fit=True,
        qat="int4",
        qat_delay=0.1,
        warmup_steps=5,
        logging_steps=2,
        save_steps=10,
        diloco_sync_every=4,
        zero_stage=2,
        distributed_auto=True,
        distributed_peers="peer1:5000",
        stream_layers=True,
        tune_vision=True,
        tune_projector=False,
        tune_language=False,
    )
    sft_keys = set(sft.to_train_overrides().keys())
    unknown_sft = sft_keys - train_fields
    assert not unknown_sft, f"SFTConfig emits keys missing from TrainSpec: {sorted(unknown_sft)}"
    assert {f.name for f in dataclasses.fields(SFTConfig)} - {"extra"}

    grpo = GRPOConfig(
        max_prompt_length=512,
        grpo_kv_mode="turbo",
        seed=42,
    )
    grpo_keys = set(grpo.to_grpo_overrides().keys())
    unknown_grpo = grpo_keys - grpo_fields
    assert not unknown_grpo, f"GRPOConfig emits keys missing from GrpoSpec: {sorted(unknown_grpo)}"
    assert {f.name for f in dataclasses.fields(GRPOConfig)} - {"extra"}


def test_fast_isq_chat_template_and_dynamic_gguf_export(monkeypatch: pytest.MonkeyPatch):
    """Verify ``get_chat_template``, ``isq`` forwarding, and ``dynamic_quant`` GGUF export."""
    from types import SimpleNamespace

    from pmetal.fast import FastLanguageModel, get_chat_template

    assert hasattr(pmetal, "get_chat_template")

    # Known preset attaches Jinja2 template without mutating unrelated fields.
    tok = SimpleNamespace(name_or_path="Qwen/Qwen3-8B", eos_token="<|im_end|>")
    out = get_chat_template(tok, chat_template="qwen3", mapping={"role": "role"}, map_eos_token=True)
    assert out is tok
    assert "<|im_start|>" in tok.chat_template
    assert tok.pmetal_chat_template_mapping == {"role": "role"}
    assert tok.pmetal_eos_token == "<|im_end|>"

    # "auto" preserves an already-configured template.
    tok_existing = SimpleNamespace(chat_template="custom-template")
    get_chat_template(tok_existing, chat_template="auto")
    assert tok_existing.chat_template == "custom-template"

    # Read-only / slots-only mock tokenizer must not crash.
    class _ReadOnlyTok:
        __slots__ = ()

    ro = _ReadOnlyTok()
    assert get_chat_template(ro, chat_template="chatml") is ro

    # `isq` validation and forwarding to InferSpec / ServeSpec.
    model, _ = FastLanguageModel.from_pretrained("Qwen/Qwen3-8B", isq="q4", load_tokenizer=False)
    assert model.isq == "q4"
    infer_spec = model.to_infer_spec("hello")
    serve_spec = model.to_serve_spec()
    assert infer_spec.isq == "q4"
    assert serve_spec.isq == "q4"

    with pytest.raises(ValueError, match="Unsupported isq mode"):
        FastLanguageModel.from_pretrained("Qwen/Qwen3-8B", isq="not-a-mode", load_tokenizer=False)

    # `dynamic_quant=True` maps to real QuantizeSpec fields (method + kl_calibrate).
    jobs_dir = CRATE.parent / "pmetal-core" / "src" / "jobs"
    quantize_fields = _rust_struct_fields(jobs_dir / "quantize.rs", "QuantizeSpec")
    captured: list[object] = []
    monkeypatch.setattr("pmetal.fast.run", lambda spec: captured.append(spec) or spec)

    model.save_pretrained_gguf("out.gguf", dynamic_quant=True)
    assert len(captured) == 1
    spec_dict = captured[0].to_dict()  # type: ignore[attr-defined]
    assert spec_dict["method"] == "dynamic"
    assert spec_dict["kl_calibrate"] is True
    assert set(spec_dict.keys()) <= quantize_fields

    captured.clear()
    model.save_pretrained_gguf("out_q4.gguf", quantization_method="q4_k_m", dynamic_quant=True)
    spec_dict_q4 = captured[0].to_dict()  # type: ignore[attr-defined]
    assert spec_dict_q4["method"] == "q4_k_m"
    assert spec_dict_q4["kl_calibrate"] is True
