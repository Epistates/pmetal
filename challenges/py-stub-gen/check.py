"""Measure peak traced Python bytes for crates/pmetal-py/stub.py offline."""

from __future__ import annotations

import json
import runpy
import textwrap
import tracemalloc
from dataclasses import dataclass

STUB_PATH = "crates/pmetal-py/stub.py"

SPEC_NAMES = (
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
)

EXPECTED_TRAIN_EXTRA = '''\
    def lora_config(self) -> dict[str, Any]:
        """The adapter configuration the spec asks for (``LoraConfig``), as a dict."""
    def training_config(self) -> dict[str, Any]:
        """The optimisation settings the spec asks for (``TrainingConfig``), as a dict.

        Raises:
            ConfigError: An optimizer or schedule name the trainer does not know.
        """
'''

EXTRA_METHODS = {"TrainSpec": EXPECTED_TRAIN_EXTRA}


@dataclass(frozen=True, slots=True)
class FieldInfo:
    name: str
    annotation: str
    label: str
    help: str | None
    flag: str | None
    options: tuple[str, ...] | None
    minimum: float | int | None
    maximum: float | int | None
    default: object


def make_spec_class(name: str, docstring: str | None, fields: tuple[FieldInfo, ...]) -> type:
    namespace = {
        "__doc__": docstring,
        "fields": classmethod(lambda cls: fields),
    }
    return type(name, (), namespace)


def build_catalog() -> list[tuple[str, type]]:
    catalog: list[tuple[str, type]] = []
    annotations = (
        "str",
        "str | None",
        "int",
        "int | None",
        "float",
        "float | None",
        "bool",
        "list[str]",
    )
    option_sets: tuple[tuple[str, ...], ...] = (
        (),
        ("adamw", "sgd", "lion", "adafactor"),
        ("cosine", "linear", "constant", "wsd"),
        ("bf16", "fp16", "fp32", "int4", "int8"),
        ('plain', 'quoted """mark"""', "alt"),
    )
    for idx, spec_name in enumerate(SPEC_NAMES):
        # Model larger training specs alongside compact utility specs.
        if idx == 0:
            field_count = 48
        elif idx < 9:
            field_count = 20 + (idx % 5) * 4
        else:
            field_count = 8 + (idx % 7) * 3

        fields: list[FieldInfo] = []
        for fidx in range(field_count):
            ann = annotations[(idx + fidx) % len(annotations)]
            if fidx % 4 == 0:
                opts: tuple[str, ...] | None = option_sets[(idx + fidx) % len(option_sets)]
            elif fidx % 4 == 2:
                opts = None
            else:
                opts = ()
            has_both_bounds = fidx % 5 == 0
            only_min = fidx % 11 == 3
            only_max = fidx % 13 == 5
            if has_both_bounds:
                minimum: float | int | None = 0 if fidx % 2 == 0 else 1e-05
                maximum: float | int | None = 1024 if fidx % 2 == 0 else 1.5
            elif only_min:
                minimum, maximum = 1, None
            elif only_max:
                minimum, maximum = None, 256
            else:
                minimum, maximum = None, None

            label = f"Field {fidx} for {spec_name}" + ("." if fidx % 2 == 0 else "")
            if fidx == 3:
                label = f"  {label}"
            if fidx % 11 == 7:
                help_text: str | None = f"Line one for {spec_name}.\nLine two details."
            elif fidx % 6 == 2:
                help_text = None
            elif fidx % 3 == 0:
                help_text = (
                    f'Controls behavior {fidx} of {spec_name} with """triple""" quotes'
                    + ("." if fidx % 6 == 0 else "")
                )
            elif fidx % 3 == 1:
                help_text = f"Optional setting {fidx} used when running {spec_name} offline"
            else:
                help_text = ""

            if fidx % 2 == 0:
                flag: str | None = f"--{spec_name.lower().removesuffix('spec')}-f{fidx}"
            elif fidx % 4 == 1:
                flag = None
            else:
                flag = ""

            if ann == "bool":
                default: object = fidx % 2 == 0
            elif ann == "int":
                default = fidx * 4
            elif ann == "float":
                default = 0.001 * (fidx + 1)
            elif ann.endswith("None"):
                default = None
            elif fidx % 7 == 0:
                default = 'sentinel """value"""'
            elif ann == "list[str]":
                default = ["a", "b"]
            else:
                default = f"default-{fidx}"

            fields.append(
                FieldInfo(
                    name=f"field_{fidx}",
                    annotation=ann,
                    label=label,
                    help=help_text,
                    flag=flag,
                    options=opts,
                    minimum=minimum,
                    maximum=maximum,
                    default=default,
                )
            )

        if idx % 6 == 0:
            docstring: str | None = (
                f"\n        Configuration spec for {spec_name}.\n\n"
                f"        Supports deterministic offline validation with {field_count} fields.\n"
                "        Trailing whitespace check:   \n\n"
                "        Examples:\n"
                f"            spec = {spec_name}()\n"
                "        "
            )
        elif idx % 6 == 1:
            docstring = f"Single-line specification for {spec_name}."
        elif idx % 6 == 2:
            docstring = None
        else:
            docstring = (
                f"Specification for {spec_name}.\n\n"
                f"        Declares {field_count} typed fields for runtime dispatch.\n"
            )

        catalog.append((spec_name, make_spec_class(spec_name, docstring, tuple(fields))))
    return catalog


def ref_options_name(spec: str) -> str:
    return spec[:-4] + "Options" if spec.endswith("Spec") else spec + "Options"


def ref_doc(text: str, indent: str) -> str:
    lines = textwrap.dedent(text).strip().splitlines()
    first = lines[0]
    rest = lines[1:]
    if not rest:
        return f'{indent}"""{first}"""\n'
    formatted = "\n".join((indent + line).rstrip() for line in rest)
    return f'{indent}"""{first}\n{formatted}\n{indent}"""\n'


def ref_field_doc(info: FieldInfo) -> str:
    chunks = [info.label.rstrip(".") + "."]
    if info.help:
        chunks.append(info.help.rstrip(".") + ".")
    if info.flag:
        chunks.append(f"Flag: ``{info.flag}``.")
    if info.options:
        rendered = ", ".join(f"``{opt}``" for opt in info.options)
        chunks.append(f"One of: {rendered}.")
    if info.minimum is not None and info.maximum is not None:
        chunks.append(f"From {info.minimum:g} to {info.maximum:g}.")
    chunks.append(f"Default: ``{info.default!r}``.")
    return " ".join(chunks).replace('"""', "'''")


def ref_spec_stub(name: str, cls: type) -> str:
    fields = cls.fields()
    opts = ref_options_name(name)
    lines = [
        "@type_check_only\n",
        f"class {opts}(TypedDict, total=False):\n",
        f'    """The fields of ``{name}``, as keyword arguments."""\n\n',
    ]
    for info in fields:
        lines.append(f"    {info.name}: {info.annotation}\n")
    lines.append("\n")
    lines.append(f"@final\nclass {name}(_Spec):\n")
    lines.append(ref_doc(cls.__doc__ or name, "    "))
    lines.append(f"    def __new__(cls, **options: Unpack[{opts}]) -> Self:\n")
    lines.append(
        ref_doc(
            """\
            Args:
                **options: Any field of the spec; the rest keep their defaults.

            Raises:
                TypeError: An unknown field, or a value of the wrong type.
            """,
            "        ",
        )
    )
    lines.append(f"    def copy(self, **changes: Unpack[{opts}]) -> Self:\n")
    lines.append('        """A copy with the given fields replaced."""\n')
    lines.append(EXTRA_METHODS.get(name, ""))
    lines.append("\n")
    for info in fields:
        lines.append(f"    {info.name}: {info.annotation}\n")
        lines.append(ref_doc(ref_field_doc(info), "    "))
    lines.append("\n")
    return "".join(lines)


def main() -> None:
    ns = runpy.run_path(STUB_PATH)
    options_name = ns["options_name"]
    doc = ns["doc"]
    field_doc = ns["field_doc"]
    spec_stub = ns["spec_stub"]

    if tuple(ns["SPEC_ORDER"]) != SPEC_NAMES:
        raise AssertionError("SPEC_ORDER mismatch against expected 31-spec catalog")

    catalog = build_catalog()
    expected_stubs = {name: ref_spec_stub(name, cls) for name, cls in catalog}

    doc_cases = [
        ("Single line.", "    "),
        ("    Indented single line.   ", ""),
        ("\n    First line.\n\n    Second line.   \n        Nested.\n", "        "),
    ]
    expected_docs = [ref_doc(text, indent) for text, indent in doc_cases]

    options_cases = ["TrainSpec", "PackExpertsSpec", "CustomJob"]
    expected_options = [ref_options_name(name) for name in options_cases]

    field_cases = [
        FieldInfo("bare", "int", "Bare label", "", "", (), None, None, 0),
        FieldInfo(
            "escaped",
            "str",
            'Label """a"""',
            'Help """b""".',
            "--escaped",
            ("x", '"""y"""'),
            0.0001,
            2.5,
            '"""z"""',
        ),
        FieldInfo("min_only", "int", "Min only.", "", "--min", (), 1, None, 1),
        FieldInfo("max_only", "int", "Max only.", "", "--max", (), None, 9, 9),
        FieldInfo("none_meta", "str | None", "None meta", None, None, None, None, None, None),
        FieldInfo("leading_ws", "int", "  Indented label", None, None, (), None, None, 0),
        FieldInfo(
            "multiline_help",
            "str",
            "Multiline",
            "First line.\nSecond line.",
            "--multi",
            ("a", "b"),
            None,
            None,
            "a",
        ),
    ]
    expected_fields = [ref_field_doc(info) for info in field_cases]

    peak = 0
    for order in (catalog, list(reversed(catalog))):
        for name, cls in order:
            tracemalloc.start()
            try:
                got = spec_stub(name, cls)
                _, used = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            if got != expected_stubs[name]:
                raise AssertionError(f"spec_stub mismatch for {name}")
            peak = max(peak, used)
            del got

    for indices in (range(len(doc_cases)), range(len(doc_cases) - 1, -1, -1)):
        for i in indices:
            text, indent = doc_cases[i]
            tracemalloc.start()
            try:
                got = doc(text, indent)
                _, used = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            if got != expected_docs[i]:
                raise AssertionError(f"doc mismatch for case {i}")
            peak = max(peak, used)

    for indices in (range(len(options_cases)), range(len(options_cases) - 1, -1, -1)):
        for i in indices:
            spec = options_cases[i]
            tracemalloc.start()
            try:
                got = options_name(spec)
                _, used = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            if got != expected_options[i]:
                raise AssertionError(f"options_name mismatch for {spec}")
            peak = max(peak, used)

    for indices in (range(len(field_cases)), range(len(field_cases) - 1, -1, -1)):
        for i in indices:
            info = field_cases[i]
            tracemalloc.start()
            try:
                got = field_doc(info)
                _, used = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            if got != expected_fields[i]:
                raise AssertionError(f"field_doc mismatch for {info.name}")
            peak = max(peak, used)

    print(json.dumps({"score": peak}))


if __name__ == "__main__":
    main()
