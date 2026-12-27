"""Generate ``py_src/pmetal/pmetal.pyi``, the type stubs of the extension module.

The job specs are the one definition of their fields, so their stubs are not
written by hand: this script reads each spec class's ``fields()`` from the
compiled module (name, type, default, flag, help) and writes the class, with
a ``TypedDict`` of its options for ``**kwargs`` typing. Everything else is
``stub_template.pyi``, which is hand-written.

    python stub.py            # rewrite the stub from the installed build
    python stub.py --check    # exit 1 if the stub on disk is not what it would write

Run after ``maturin develop``. ``tests/test_stubs.py`` runs the check.
"""

from __future__ import annotations

import argparse
import io
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "stub_template.pyi"
OUTPUT = HERE / "py_src" / "pmetal" / "pmetal.pyi"

#: Spec classes in stub order: the training specs first, then the rest.
SPEC_ORDER = [
    "TrainSpec",
    "InferSpec",
    "ServeSpec",
    "GrpoSpec",
    "PreferenceSpec",
    "DistillSpec",
    "RlkdSpec",
    "EmbedTrainSpec",
    "PretrainSpec",
    "QuantizeSpec",
    "ImatrixSpec",
    "MergeSpec",
    "FuseSpec",
    "EvalSpec",
    "BenchSpec",
    "DflashSpec",
    "TrainMtpSpec",
    "TrainDraftSpec",
    "TrainDiffusionSpec",
    "DecideSpec",
    "TokenizeSpec",
    "VocodeSpec",
    "SpeakSpec",
    "TranscribeSpec",
    "UpscaleSpec",
    "ImageSpec",
    "ComposeSpec",
    "VideoSpec",
    "TrainTtsSpec",
    "TrainAsrSpec",
    "PackExpertsSpec",
]

#: Methods a spec class has beyond the common ones.
EXTRA_METHODS = {
    "TrainSpec": '''\
    def lora_config(self) -> dict[str, Any]:
        """The adapter configuration the spec asks for (``LoraConfig``), as a dict."""
    def training_config(self) -> dict[str, Any]:
        """The optimisation settings the spec asks for (``TrainingConfig``), as a dict.

        Raises:
            ConfigError: An optimizer or schedule name the trainer does not know.
        """
''',
}


def options_name(spec: str) -> str:
    """``TrainSpec`` -> ``TrainOptions``."""
    return spec.removesuffix("Spec") + "Options"


def _escape_doc(text: str) -> str:
    return text.replace('"""', "'''") if '"""' in text else text


def _write_doc(write: Callable[[str], int], text: str, indent: str) -> None:
    """Write an indented docstring without regex dedent overhead on simple inputs."""
    if "\n" not in text:
        write(indent)
        write('"""')
        write(text.strip())
        write('"""\n')
        return
    # Compute common leading whitespace margin across non-blank lines (matching textwrap.dedent).
    lines = text.splitlines()
    start = 0
    while start < len(lines) and (not lines[start] or lines[start].isspace()):
        start += 1
    end = len(lines)
    while end > start and (not lines[end - 1] or lines[end - 1].isspace()):
        end -= 1
    margin: str | None = None
    for idx in range(start, end):
        line = lines[idx]
        if not line or line.isspace():
            continue
        stripped = line.lstrip(" \t")
        prefix = line[: len(line) - len(stripped)]
        if margin is None:
            margin = prefix
        elif prefix.startswith(margin):
            pass
        elif margin.startswith(prefix):
            margin = prefix
        else:
            common = 0
            limit = min(len(margin), len(prefix))
            while common < limit and margin[common] == prefix[common]:
                common += 1
            margin = margin[:common]
    trim = len(margin) if margin else 0
    first = lines[start][trim:].lstrip() if start < end else ""
    if start + 1 >= end:
        write(indent)
        write('"""')
        write(first.rstrip())
        write('"""\n')
        return
    write(indent)
    write('"""')
    write(first)
    for idx in range(start + 1, end):
        line = lines[idx]
        write("\n")
        if line and not line.isspace():
            content = line[trim:].rstrip()
            if content:
                write(indent)
                write(content)
    write("\n")
    write(indent)
    write('"""\n')


def _write_field_doc(write: Callable[[str], int], info: object) -> None:
    """Write the attribute docstring text for a field directly to ``write``."""
    label = info.label.rstrip(".")  # type: ignore[attr-defined]
    write(_escape_doc(label))
    write(".")
    help_text = info.help  # type: ignore[attr-defined]
    if help_text:
        write(" ")
        write(_escape_doc(help_text.rstrip(".")))
        write(".")
    flag = info.flag  # type: ignore[attr-defined]
    if flag:
        write(" Flag: ``")
        write(_escape_doc(flag))
        write("``.")
    options = info.options  # type: ignore[attr-defined]
    if options:
        write(" One of: ")
        for idx, opt in enumerate(options):
            if idx:
                write(", ")
            write("``")
            write(_escape_doc(opt))
            write("``")
        write(".")
    minimum = info.minimum  # type: ignore[attr-defined]
    maximum = info.maximum  # type: ignore[attr-defined]
    if minimum is not None and maximum is not None:
        write(f" From {minimum:g} to {maximum:g}.")
    write(" Default: ``")
    write(_escape_doc(repr(info.default)))  # type: ignore[attr-defined]
    write("``.")


def doc(text: str, indent: str) -> str:
    """A docstring, indented."""
    out = io.StringIO()
    _write_doc(out.write, text, indent)
    return out.getvalue()


def field_doc(info: object) -> str:
    """The attribute docstring of a field."""
    out = io.StringIO()
    _write_field_doc(out.write, info)
    return out.getvalue()


def spec_stub(name: str, cls: type) -> str:
    """The stub of one spec class, with its options ``TypedDict``."""
    fields = cls.fields()  # type: ignore[attr-defined]
    options = options_name(name)
    out = io.StringIO()
    write = out.write
    write("@type_check_only\nclass ")
    write(options)
    write('(TypedDict, total=False):\n    """The fields of ``')
    write(name)
    write('``, as keyword arguments."""\n\n')
    for info in fields:
        write("    ")
        write(info.name)
        write(": ")
        write(info.annotation)
        write("\n")
    write("\n@final\nclass ")
    write(name)
    write("(_Spec):\n")
    _write_doc(write, cls.__doc__ or name, "    ")
    write("    def __new__(cls, **options: Unpack[")
    write(options)
    write("]) -> Self:\n")
    write(
        '        """Args:\n'
        "            **options: Any field of the spec; the rest keep their defaults.\n\n"
        "        Raises:\n"
        "            TypeError: An unknown field, or a value of the wrong type.\n"
        '        """\n'
    )
    write("    def copy(self, **changes: Unpack[")
    write(options)
    write(']) -> Self:\n        """A copy with the given fields replaced."""\n')
    extra = EXTRA_METHODS.get(name)
    if extra:
        write(extra)
    write("\n")
    for info in fields:
        write("    ")
        write(info.name)
        write(": ")
        write(info.annotation)
        write("\n")
        label = info.label  # type: ignore[attr-defined]
        help_text = info.help  # type: ignore[attr-defined]
        flag = info.flag  # type: ignore[attr-defined]
        options = info.options  # type: ignore[attr-defined]
        if (
            "\n" not in label
            and (not help_text or "\n" not in help_text)
            and (not flag or "\n" not in flag)
            and (not options or all("\n" not in o for o in options))
            and not label[:1].isspace()
        ):
            write('    """')
            _write_field_doc(write, info)
            write('"""\n')
        else:
            write(doc(field_doc(info), "    "))
    write("\n")
    return out.getvalue()


def call_options(name: str, cls: type, positional: tuple[str, ...], used_by: str) -> str:
    """A ``TypedDict`` of a spec's fields minus the ones a function takes positionally."""
    out = ["@type_check_only\n", f"class {name}(TypedDict, total=False):\n"]
    out.append(f'    """The fields of ``{cls.__name__}`` that ``{used_by}`` takes as keyword arguments."""\n\n')
    for info in cls.fields():  # type: ignore[attr-defined]
        if info.name not in positional:
            out.append(f"    {info.name}: {info.annotation}\n")
    out.append("\n")
    return "".join(out)


def infer_stub(spec_cls: type, unsupported: tuple[str, ...]) -> str:
    """``infer`` and ``infer_with_metrics``, typed by ``InferSpec``'s fields."""
    out = [call_options("InferCallOptions", spec_cls, ("model", "prompt", *unsupported), "infer")]
    out.append("INFER_COMMAND_LINE_ONLY: tuple[str, ...]\n")
    out.append(
        doc(
            "The ``InferSpec`` fields only the command line honours: ``infer`` raises "
            "``ConfigError`` for one that is set. Run the spec with ``pmetal.run``.",
            "",
        )
    )
    common = textwrap.dedent(
        """\
    Options are the fields of ``InferSpec`` (``InferSpec.fields()``), with the
    same defaults: a sampling option left out takes the model's own value. The
    model is loaded for the call; for many prompts against one model, keep a
    ``Model``.

    Raises:
        ConfigError: An option is invalid, or is one only the command line honours.
        KeyboardInterrupt: On Ctrl-C, after the token in flight.
    """
    )
    out.append("\n")
    out.append("def infer(model: str | os.PathLike[str], prompt: str, **options: Unpack[InferCallOptions]) -> str:\n")
    out.append(doc("Generate text for one prompt and return it.\n\n" + common, "    "))
    out.append("\n")
    out.append(
        "def infer_with_metrics(\n    model: str | os.PathLike[str], prompt: str, **options: Unpack[InferCallOptions]\n) -> InferResult:\n"
    )
    out.append(
        doc(
            "Like ``infer``, with the generation's statistics: token counts, why it "
            "stopped, its time, and the acceptance statistics of speculative decoding.\n\n" + common,
            "    ",
        )
    )
    return "".join(out)


def generate() -> str:
    """The stub text for the installed build."""
    from pmetal import pmetal as native

    specs = "".join(spec_stub(name, getattr(native, name)) for name in SPEC_ORDER)
    specs += call_options("TrainCallOptions", native.TrainSpec, ("model", "dataset"), "finetune")
    specs += call_options("GrpoCallOptions", native.GrpoSpec, ("model", "dataset"), "grpo")
    unsupported = tuple(native.INFER_COMMAND_LINE_ONLY)
    infer = infer_stub(native.InferSpec, unsupported)
    architectures = "".join(
        f"    {name}: ClassVar[ModelArchitecture]\n"
        for name, value in vars(native.ModelArchitecture).items()
        if isinstance(value, native.ModelArchitecture)
    )
    text = TEMPLATE.read_text().replace("    # @@ARCHITECTURES@@\n", architectures)
    text = text.replace("# @@SPECS@@\n", specs)
    text = text.replace("# @@INFER@@\n", infer)
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail if the stub is out of date")
    args = parser.parse_args()
    text = generate()
    if args.check:
        if not OUTPUT.exists() or OUTPUT.read_text() != text:
            print(f"{OUTPUT} is out of date: run `just update-python-stub`", file=sys.stderr)
            return 1
        return 0
    OUTPUT.write_text(text)
    print(f"wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
