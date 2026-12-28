"""Unsloth / TRL-compatible ergonomic facade for Apple Silicon local training.

Provides :class:`FastLanguageModel`, :class:`SFTConfig`, :class:`SFTTrainer`,
:class:`GRPOConfig`, and :class:`GRPOTrainer` built directly on PMetal's Rust
specs and native Apple Silicon engines::

    from pmetal import FastLanguageModel, SFTConfig, SFTTrainer

    model, tokenizer = FastLanguageModel.from_pretrained(
        "Qwen/Qwen3-0.6B",
        max_seq_length=2048,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model, r=16, lora_alpha=32, use_rslora=True,
    )
    result = SFTTrainer(
        model=model,
        train_dataset="train.jsonl",
        args=SFTConfig(output_dir="./out", num_train_epochs=1, auto_fit=True),
    ).train()
    model.save_pretrained_gguf("./out/model.gguf", quantization_method="q4_k_m")
"""

from __future__ import annotations

import contextlib
import json
import shutil
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._jobs import JobResult, run
from .pmetal import (
    FuseSpec,
    GenerationConfig,
    GrpoResult,
    GrpoSpec,
    GrpoTrainer,
    InferSpec,
    Model,
    QuantizeSpec,
    ServeSpec,
    Tokenizer,
    Trainer,
    TrainResult,
    TrainSpec,
)

# Standard attention and MLP projection names for FastVisionModel module flags.
_ATTENTION_MODULES: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
_MLP_MODULES: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")
# Hub/loader-only kwargs that must never leak into TrainSpec(**kwargs).
_NON_TRAIN_OPTIONS: frozenset[str] = frozenset({"token", "revision", "local_files_only", "cache_dir", "isq"})

# Map common Unsloth/GGUF quantization method aliases to PMetal QuantizeSpec methods.
_GGUF_QUANT_ALIASES: dict[str, str] = {
    "dynamic": "dynamic",
    "auto": "dynamic",
    "q4_k_m": "q4_k_m",
    "q4_k_s": "q4_k_s",
    "q5_k_m": "q5_k_m",
    "q5_k_s": "q5_k_s",
    "q6_k": "q6_k",
    "q8_0": "q8_0",
    "q3_k_m": "q3_k_m",
    "q2_k": "q2_k",
    "f16": "f16",
    "bf16": "bf16",
    "f32": "f32",
    "fast_quantized": "q4_k_m",
    "not_quantized": "f16",
}

# Valid in-situ quantization (ISQ) modes accepted by PMetal's InferSpec / ServeSpec.
_VALID_ISQ_MODES: frozenset[str] = frozenset(
    {
        "off",
        "none",
        "q4",
        "q6",
        "q8",
        "mxfp4",
        "nvfp4",
        "dynamic-q4",
        "dynamic-q8",
        "auto",
        "dq4",
        "dq8",
        "4bit",
        "6bit",
        "8bit",
    }
)

# Built-in chat template presets matching Unsloth's get_chat_template ergonomics.
_CHATML = (
    "{% for message in messages %}"
    "{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n'}}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{'<|im_start|>assistant\n'}}{% endif %}"
)
_LLAMA3 = (
    "{{ bos_token }}{% for message in messages %}"
    "{{ '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n' + message['content'] + '<|eot_id|>' }}"
    "{% endfor %}{% if add_generation_prompt %}{{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}{% endif %}"
)
_GEMMA = (
    "{{ bos_token }}{% for message in messages %}"
    "{{ '<start_of_turn>' + ('model' if message['role'] == 'assistant' else message['role'])"
    " + '\n' + message['content'] + '<end_of_turn>\n' }}"
    "{% endfor %}{% if add_generation_prompt %}{{ '<start_of_turn>model\n' }}{% endif %}"
)
_CHAT_TEMPLATES: dict[str, str] = {
    "chatml": _CHATML,
    "qwen-2.5": _CHATML,
    "qwen3": _CHATML,
    "llama-3": _LLAMA3,
    "llama3": _LLAMA3,
    "llama-3.1": _LLAMA3,
    "mistral": (
        "{{ bos_token }}{% for message in messages %}"
        "{% if message['role'] == 'user' %}{{ '[INST] ' + message['content'] + ' [/INST]' }}"
        "{% elif message['role'] == 'assistant' %}{{ message['content'] + eos_token }}{% endif %}{% endfor %}"
    ),
    "gemma": _GEMMA,
    "gemma-2": _GEMMA,
    "gemma-3": _GEMMA,
    "phi-3": (
        "{% for message in messages %}"
        "{{ '<|' + message['role'] + '|>\n' + message['content'] + '<|end|>\n' }}"
        "{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>\n' }}{% endif %}"
    ),
    "zephyr": (
        "{% for message in messages %}"
        "{{ '<|' + message['role'] + '|>\n' + message['content'] + '</s>\n' }}"
        "{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>\n' }}{% endif %}"
    ),
    "alpaca": (
        "{% for message in messages %}"
        "{% if message['role'] == 'system' %}{{ message['content'] + '\n\n' }}"
        "{% elif message['role'] == 'user' %}{{ '### Instruction:\n' + message['content'] + '\n\n### Response:\n' }}"
        "{% elif message['role'] == 'assistant' %}{{ message['content'] + '\n\n' }}{% endif %}{% endfor %}"
    ),
}


def _validate_isq(isq: str | None) -> str | None:
    if isq is None:
        return None
    normalized = isq.strip().lower()
    if not normalized or normalized not in _VALID_ISQ_MODES:
        allowed = ", ".join(sorted(_VALID_ISQ_MODES))
        raise ValueError(f"Unsupported isq mode {isq!r}; expected one of: {allowed}")
    return normalized


def _infer_chat_template_key(tokenizer: Any) -> str:
    name = str(getattr(tokenizer, "name_or_path", "") or "").lower()
    for token, key in (
        ("llama-3", "llama-3"),
        ("llama3", "llama-3"),
        ("qwen3", "qwen3"),
        ("qwen2.5", "qwen-2.5"),
        ("qwen-2.5", "qwen-2.5"),
        ("gemma-3", "gemma-3"),
        ("gemma-2", "gemma-2"),
        ("gemma", "gemma"),
        ("mistral", "mistral"),
        ("phi-3", "phi-3"),
        ("zephyr", "zephyr"),
        ("alpaca", "alpaca"),
    ):
        if token in name:
            return key
    return "chatml"


def get_chat_template(
    tokenizer: Any,
    chat_template: str = "auto",
    mapping: Mapping[str, str] | None = None,
    map_eos_token: bool = True,
) -> Any:
    """Attach a chat template and optional role mapping to ``tokenizer``.

    For immutable PMetal tokenizers, use the returned copy. Mapping keys
    are source role names and values are the roles expected by the template.
    Mirrors ``unsloth.chat_templates.get_chat_template`` while tolerating
    lightweight, read-only, or mock tokenizer objects without raising.
    """
    requested = (chat_template or "auto").strip()
    key = requested.lower()
    if key == "auto":
        existing = getattr(tokenizer, "chat_template", None)
        resolved = (
            existing
            if isinstance(existing, str) and existing.strip()
            else _CHAT_TEMPLATES[_infer_chat_template_key(tokenizer)]
        )
    else:
        resolved = _CHAT_TEMPLATES.get(key, requested)

    if isinstance(tokenizer, Tokenizer):
        return tokenizer.with_chat_template(resolved, dict(mapping or {}), map_eos_token)

    with contextlib.suppress(AttributeError, TypeError):
        tokenizer.chat_template = resolved

    if mapping is not None:
        with contextlib.suppress(AttributeError, TypeError):
            tokenizer.pmetal_chat_template_mapping = dict(mapping)

    if map_eos_token:
        eos = getattr(tokenizer, "eos_token", None)
        if eos is None and isinstance(mapping, Mapping):
            eos = mapping.get("eos_token")
        if eos is not None:
            with contextlib.suppress(AttributeError, TypeError):
                tokenizer.pmetal_eos_token = eos

    return tokenizer


def _resolve_quantization(
    load_in_4bit: bool,
    load_in_8bit: bool,
    quantization: str | None,
) -> str | None:
    if quantization is not None:
        return None if quantization.strip().lower() in ("", "none") else quantization
    if load_in_4bit:
        return "nf4"
    if load_in_8bit:
        return "int8"
    return None


def _resolve_adapter_path(output_dir: str | Path) -> str:
    """Resolve the saved PEFT adapter weights path inside ``output_dir``."""
    out = Path(output_dir)
    peft = out / "adapter_model.safetensors"
    legacy = out / "lora_weights.safetensors"
    if peft.is_file() or not legacy.is_file():
        return str(peft)
    return str(legacy)


def _resolve_gradient_checkpointing(value: bool | str) -> bool:
    if isinstance(value, str):
        return value.strip().lower() not in ("", "false", "0", "none", "off")
    return bool(value)


def _stage_dataset_managed(
    dataset: str | Path | Iterable[Mapping[str, Any]] | Any,
    output_dir: str | Path,
    name: str,
) -> tuple[str, Path | None]:
    """Normalize a dataset to a JSONL path, returning ``(path, temp_path)``.

    ``temp_path`` is set when this call created a temporary ``.pmetal_*.jsonl``
    file that the caller should remove once training finishes.
    """
    if isinstance(dataset, (str, Path)):
        return str(dataset), None

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    staged = out_root / f".pmetal_{name}.jsonl"

    # Duck-typed Hugging Face datasets.Dataset (has .to_json(path, orient=...))
    to_json = getattr(dataset, "to_json", None)
    if callable(to_json):
        to_json(str(staged))
        return str(staged), staged

    if isinstance(dataset, Iterable):
        with staged.open("w", encoding="utf-8") as fh:
            for row in dataset:
                if not isinstance(row, Mapping):
                    raise TypeError(f"Expected mapping rows in {name} dataset, got {type(row).__name__}")
                fh.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
        return str(staged), staged

    raise TypeError(
        f"Unsupported {name} dataset type {type(dataset).__name__}: expected str, Path, "
        "HuggingFace Dataset (.to_json), or iterable of dicts"
    )


def _stage_dataset(
    dataset: str | Path | Iterable[Mapping[str, Any]] | Any,
    output_dir: str | Path,
    name: str,
) -> str:
    """Normalize a dataset path, HF ``Dataset``, or in-memory rows to a JSONL file path."""
    path, _ = _stage_dataset_managed(dataset, output_dir, name)
    return path


def _cleanup_staged(paths: Sequence[Path | None]) -> None:
    for path in paths:
        if path is not None:
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)


def _apply_peft_config(model: FastLanguageModel, peft_config: Any) -> FastLanguageModel:
    """Copy standard PEFT ``LoraConfig`` attributes onto ``model``."""
    if peft_config is None:
        return model
    kwargs: dict[str, Any] = {}
    for src, dst in (
        ("r", "r"),
        ("lora_alpha", "lora_alpha"),
        ("lora_dropout", "lora_dropout"),
        ("use_rslora", "use_rslora"),
        ("use_dora", "use_dora"),
    ):
        val = getattr(peft_config, src, None)
        if val is not None:
            kwargs[dst] = val
    target_modules = getattr(peft_config, "target_modules", None)
    if target_modules is not None:
        if isinstance(target_modules, str):
            kwargs["target_modules"] = [target_modules]
        elif isinstance(target_modules, Iterable):
            kwargs["target_modules"] = list(target_modules)
    if kwargs:
        return FastLanguageModel.get_peft_model(model, **kwargs)
    return model


def _iter_dataset_rows(dataset: str | Path | Iterable[Mapping[str, Any]] | Any) -> Iterable[Mapping[str, Any]]:
    if isinstance(dataset, (str, Path)):
        with Path(dataset).open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    yield json.loads(line)
        return
    for row in dataset:
        if not isinstance(row, Mapping):
            raise TypeError(f"Expected mapping rows in dataset, got {type(row).__name__}")
        yield row


def _prepare_dataset(
    dataset: str | Path | Iterable[Mapping[str, Any]] | Any,
    *,
    formatting_func: Callable[..., Any] | None = None,
    dataset_text_field: str | None = None,
) -> Any:
    """Apply ``formatting_func`` or ``dataset_text_field`` when formatting rows."""
    if formatting_func is None and (dataset_text_field is None or isinstance(dataset, (str, Path))):
        return dataset
    out_rows: list[dict[str, Any]] = []
    for row in _iter_dataset_rows(dataset):
        if formatting_func is not None:
            formatted = formatting_func(row)
            if isinstance(formatted, str):
                out_rows.append({"text": formatted})
            elif isinstance(formatted, Mapping):
                out_rows.append(dict(formatted))
            elif isinstance(formatted, Iterable):
                for item in formatted:
                    if isinstance(item, str):
                        out_rows.append({"text": item})
                    elif isinstance(item, Mapping):
                        out_rows.append(dict(item))
                    else:
                        raise TypeError(f"formatting_func yielded unsupported item type {type(item).__name__}")
            else:
                raise TypeError(f"formatting_func returned unsupported type {type(formatted).__name__}")
        elif dataset_text_field is not None:
            mapped = dict(row)
            if dataset_text_field in mapped and "text" not in mapped:
                mapped["text"] = mapped[dataset_text_field]
            out_rows.append(mapped)
    return out_rows


def _extract_input_ids(input_ids: Any) -> list[int]:
    """Normalize a 1D or batch-1 2D token-id sequence/tensor into ``list[int]``."""
    tolist = getattr(input_ids, "tolist", None)
    raw = tolist() if callable(tolist) else input_ids
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        if len(raw) == 1 and isinstance(raw[0], Sequence) and not isinstance(raw[0], (str, bytes)):
            raw = raw[0]
        return [int(tok) for tok in raw]
    raise TypeError(f"Unsupported input_ids type {type(input_ids).__name__}")


class FastLanguageModel:
    """Unsloth-compatible Apple Silicon handle for LoRA/QLoRA/QAT/GRPO & export.

    Holds the declarative model/adapter configuration until training, inference,
    or export runs, so loading a 4-bit or BF16 configuration never wastes double
    unified memory before the Rust training engine opens the weights.
    """

    def __init__(
        self,
        model_name: str,
        *,
        max_seq_length: int = 2048,
        quantization: str | None = None,
        isq: str | None = None,
        qat: str | None = None,
        qat_delay: float = 0.0,
        auto_fit: bool = False,
        lora_r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.0,
        use_rslora: bool = False,
        use_dora: bool = False,
        target_modules: Sequence[str] | None = None,
        gradient_checkpointing: bool = True,
        seed: int = 42,
        adapter_path: str | None = None,
        revision: str | None = None,
        token: str | None = None,
        local_files_only: bool = False,
        cache_dir: str | Path | None = None,
        extra_train_options: dict[str, Any] | None = None,
    ) -> None:
        self.model_name = model_name
        self.max_seq_length = max_seq_length
        self.quantization = quantization
        self.isq = _validate_isq(isq)
        self.qat = qat
        self.qat_delay = float(qat_delay)
        self.auto_fit = auto_fit
        self.lora_r = lora_r
        self.lora_alpha = float(lora_alpha)
        self.lora_dropout = float(lora_dropout)
        self.use_rslora = use_rslora
        self.use_dora = use_dora
        self.target_modules: list[str] = list(target_modules) if target_modules else []
        self.gradient_checkpointing = gradient_checkpointing
        self.seed = seed
        self.adapter_path = adapter_path
        self.revision = revision
        self.token = token
        self.local_files_only = bool(local_files_only)
        self.cache_dir: str | None = str(cache_dir) if cache_dir is not None else None
        filtered = {k: v for k, v in (extra_train_options or {}).items() if k not in _NON_TRAIN_OPTIONS}
        self.extra_train_options: dict[str, Any] = filtered
        self._inference_mode = False
        self._loaded_model: Model | None = None
        self._loaded_key: tuple[Any, ...] | None = None
        self._tokenizer: Tokenizer | None = None

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        *,
        max_seq_length: int = 2048,
        dtype: str | None = None,
        load_in_4bit: bool = False,
        load_in_8bit: bool = False,
        quantization: str | None = None,
        isq: str | None = None,
        qat: str | None = None,
        qat_delay: float = 0.0,
        auto_fit: bool = False,
        load_tokenizer: bool = True,
        token: str | None = None,
        revision: str | None = None,
        local_files_only: bool = False,
        cache_dir: str | Path | None = None,
        **extra_train_options: Any,
    ) -> tuple[FastLanguageModel, Tokenizer | None]:
        """Configure a model handle and optionally load its tokenizer.

        Mirrors ``unsloth.FastLanguageModel.from_pretrained`` while routing
        directly to PMetal's native Apple Silicon Metal/MLX backend. Allows
        online Hub downloads unless ``local_files_only=True``.
        """
        _ = dtype  # PMetal automatically selects optimal BF16/FP16 on Apple Silicon
        resolved_quant = _resolve_quantization(load_in_4bit, load_in_8bit, quantization)
        handle = cls(
            model_name=model_name,
            max_seq_length=max_seq_length,
            quantization=resolved_quant,
            isq=isq,
            qat=qat,
            qat_delay=qat_delay,
            auto_fit=auto_fit,
            revision=revision,
            token=token,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
            extra_train_options=extra_train_options,
        )
        tokenizer: Tokenizer | None = None
        if load_tokenizer:
            model_path = Path(model_name)
            if not model_path.is_dir():
                from .pmetal import PMetalError, download_model

                with contextlib.suppress(PMetalError, OSError):
                    cached = download_model(
                        model_name,
                        revision=revision,
                        token=token,
                        offline=True if local_files_only else None,
                        cache_dir=cache_dir,
                    )
                    model_path = Path(cached)
            if model_path.is_dir():
                tokenizer = Tokenizer.from_pretrained(str(model_path))
                handle._tokenizer = tokenizer
        return handle, tokenizer

    @property
    def tokenizer(self) -> Tokenizer | None:
        """Tokenizer loaded alongside this handle, if available locally."""
        return self._tokenizer

    @property
    def inference_mode(self) -> bool:
        """Whether :meth:`for_inference` has been called on this handle."""
        return self._inference_mode

    @classmethod
    def get_peft_model(
        cls,
        model: FastLanguageModel,
        *,
        r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.0,
        use_rslora: bool = False,
        use_dora: bool = False,
        use_gradient_checkpointing: bool | str = "unsloth",
        random_state: int = 42,
        target_modules: Sequence[str] | None = None,
        **extra_train_options: Any,
    ) -> FastLanguageModel:
        """Attach LoRA/QLoRA/DoRA adapter hyperparameters to ``model``."""
        model.lora_r = int(r)
        model.lora_alpha = float(lora_alpha)
        model.lora_dropout = float(lora_dropout)
        model.use_rslora = bool(use_rslora)
        model.use_dora = bool(use_dora)
        if target_modules is not None:
            model.target_modules = list(target_modules)
        model.gradient_checkpointing = _resolve_gradient_checkpointing(use_gradient_checkpointing)
        model.seed = int(random_state)
        model.extra_train_options.update(extra_train_options)
        return model

    @classmethod
    def for_inference(cls, model: FastLanguageModel) -> FastLanguageModel:
        """Switch ``model`` to native inference mode."""
        model._inference_mode = True
        return model

    def close(self) -> None:
        """Release any resident inference model and its unified memory."""
        if self._loaded_model is not None:
            close_fn = getattr(self._loaded_model, "close", None)
            if callable(close_fn):
                close_fn()
            self._loaded_model = None
        self._loaded_key = None

    def __enter__(self) -> FastLanguageModel:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    @classmethod
    def for_training(cls, model: FastLanguageModel) -> FastLanguageModel:
        """Switch ``model`` back to training mode and release cached inference weights."""
        model._inference_mode = False
        model.close()
        return model

    def to_train_spec(self, dataset: str, **overrides: Any) -> TrainSpec:
        """Build a validated :class:`pmetal.TrainSpec` from this handle's settings."""
        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "dataset": dataset,
            "max_seq_len": self.max_seq_length,
            "lora_r": self.lora_r,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "rslora": self.use_rslora,
            "dora": self.use_dora,
            "no_gradient_checkpointing": not self.gradient_checkpointing,
            "seed": self.seed,
        }
        if self.quantization is not None:
            kwargs["quantization"] = self.quantization
        if self.target_modules:
            kwargs["lora_targets"] = list(self.target_modules)
        if self.auto_fit:
            kwargs["auto_fit"] = True
        if self.qat is not None:
            kwargs["qat"] = self.qat
            kwargs["qat_delay"] = self.qat_delay
        kwargs.update(self.extra_train_options)
        kwargs.update(overrides)
        return TrainSpec(**kwargs)

    def to_grpo_spec(self, dataset: str, **overrides: Any) -> GrpoSpec:
        """Build a validated :class:`pmetal.GrpoSpec` from this handle's settings."""
        import warnings

        ignored: list[str] = []
        if self.quantization is not None:
            ignored.append(f"quantization={self.quantization!r}")
        if self.lora_dropout > 0.0:
            ignored.append(f"lora_dropout={self.lora_dropout}")
        if self.use_rslora:
            ignored.append("use_rslora=True")
        if self.use_dora:
            ignored.append("use_dora=True")
        if self.target_modules:
            ignored.append("target_modules")
        if not self.gradient_checkpointing:
            ignored.append("gradient_checkpointing=False")
        if self.qat is not None:
            ignored.append(f"qat={self.qat!r}")
        if self.auto_fit:
            ignored.append("auto_fit=True")
        if ignored:
            warnings.warn(
                "GrpoSpec does not accept these SFT-only FastLanguageModel options "
                f"and they will not be applied: {', '.join(ignored)}",
                UserWarning,
                stacklevel=2,
            )
        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "dataset": dataset,
            "max_seq_len": self.max_seq_length,
            "lora_r": self.lora_r,
            "lora_alpha": self.lora_alpha,
            "seed": self.seed,
        }
        kwargs.update(overrides)
        return GrpoSpec(**kwargs)

    def to_infer_spec(self, prompt: str = "", **overrides: Any) -> InferSpec:
        """Build a validated :class:`pmetal.InferSpec` forwarding ``lora`` and ``isq``."""
        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "prompt": prompt,
        }
        if self.adapter_path is not None:
            kwargs["lora"] = self.adapter_path
        if self.isq is not None:
            kwargs["isq"] = self.isq
        kwargs.update(overrides)
        return InferSpec(**kwargs)

    def to_serve_spec(self, **overrides: Any) -> ServeSpec:
        """Build a validated :class:`pmetal.ServeSpec` forwarding ``lora`` and ``isq``."""
        kwargs: dict[str, Any] = {
            "model": self.model_name,
        }
        if self.adapter_path is not None:
            kwargs["lora"] = self.adapter_path
        if self.isq is not None:
            kwargs["isq"] = self.isq
        kwargs.update(overrides)
        return ServeSpec(**kwargs)

    def train(
        self,
        dataset: str | Path | Iterable[Mapping[str, Any]] | Any,
        *,
        callbacks: Sequence[object] | None = None,
        **overrides: Any,
    ) -> TrainResult:
        """Run SFT / LoRA / QLoRA / QAT fine-tuning in-process."""
        out_dir = overrides.get("output_dir", "./output")
        temp_files: list[Path | None] = []
        try:
            staged, temp_train = _stage_dataset_managed(dataset, out_dir, "train")
            temp_files.append(temp_train)
            if "eval_dataset" in overrides and overrides["eval_dataset"] is not None:
                eval_staged, temp_eval = _stage_dataset_managed(overrides["eval_dataset"], out_dir, "eval")
                temp_files.append(temp_eval)
                overrides["eval_dataset"] = eval_staged
            spec = self.to_train_spec(staged, **overrides)
            trainer = Trainer(spec)
            if callbacks:
                for cb in callbacks:
                    trainer.add_callback(cb)
            result = trainer.train()
            self.adapter_path = _resolve_adapter_path(spec.output_dir)
            self.close()
            return result
        finally:
            _cleanup_staged(temp_files)

    def grpo(
        self,
        dataset: str | Path | Iterable[Mapping[str, Any]] | Any,
        *,
        reward_funcs: Sequence[Callable[..., Sequence[float]]] | None = None,
        reward_weights: Sequence[float] | None = None,
        callbacks: Sequence[object] | None = None,
        **overrides: Any,
    ) -> GrpoResult:
        """Run GRPO / DAPO / GSPO reasoning reinforcement learning in-process."""
        out_dir = overrides.get("output_dir", "./output/grpo")
        temp_files: list[Path | None] = []
        try:
            staged, temp_train = _stage_dataset_managed(dataset, out_dir, "grpo_train")
            temp_files.append(temp_train)
            spec = self.to_grpo_spec(staged, **overrides)
            result = GrpoTrainer(spec, reward_funcs, reward_weights, callbacks).train()
            self.adapter_path = _resolve_adapter_path(spec.output_dir)
            self.close()
            return result
        finally:
            _cleanup_staged(temp_files)

    def _ensure_loaded_model(self) -> Model:
        effective_isq = None if self.isq in (None, "off", "none") else self.isq
        key = (self.model_name, self.adapter_path, effective_isq, self.revision, self.token)
        if self._loaded_model is None or self._loaded_key != key:
            self.close()
            load_kwargs: dict[str, Any] = {}
            if effective_isq is not None:
                load_kwargs["isq"] = effective_isq
            if self.adapter_path is not None:
                load_kwargs["lora"] = self.adapter_path
            if self.revision is not None:
                load_kwargs["revision"] = self.revision
            if self.token is not None:
                load_kwargs["token"] = self.token
            self._loaded_model = Model.load(self.model_name, **load_kwargs)
            self._loaded_key = key
        return self._loaded_model

    def generate(
        self,
        prompt: str | None = None,
        *,
        input_ids: Sequence[int] | Any | None = None,
        max_tokens: int | None = None,
        max_new_tokens: int | None = None,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 40,
        do_sample: bool | None = None,
        repetition_penalty: float | None = None,
        stop_tokens: Sequence[int] | None = None,
        seed: int | None = None,
    ) -> str:
        """Generate text using PMetal's native Apple Silicon inference engine.

        Keeps both base and LoRA-adapted models resident across calls and
        respects ``self.isq``. Accepts HuggingFace-style ``max_new_tokens`` and
        ``input_ids`` arguments in addition to ``prompt`` and ``max_tokens``.
        """
        if prompt is None and input_ids is None:
            raise ValueError("either prompt or input_ids must be provided")
        resolved_max_tokens = (
            max_new_tokens if max_new_tokens is not None else (max_tokens if max_tokens is not None else 256)
        )
        resolved_temp = 0.0 if do_sample is False else temperature
        model = self._ensure_loaded_model()
        if prompt is None:
            ids = _extract_input_ids(input_ids)
            tok = self._tokenizer if self._tokenizer is not None else model.tokenizer
            prompt = tok.decode(ids)
        cfg = GenerationConfig(
            max_tokens=resolved_max_tokens,
            temperature=resolved_temp,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            stop_tokens=stop_tokens,
            seed=seed,
        )
        return model.generate(prompt, cfg)

    def save_pretrained(self, save_directory: str | Path) -> Path:
        """Copy trained adapter weights (and adjacent config/manifest) to ``save_directory``."""
        if self.adapter_path is None:
            raise ValueError("no trained adapter to save — call train() or grpo() first")
        src = Path(self.adapter_path)
        if not src.is_file():
            raise FileNotFoundError(f"trained adapter weights not found at {src}")
        dst = Path(save_directory)
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst / src.name)
        parent = src.parent
        for sidecar in ("adapter_config.json", "run_manifest.json"):
            side_path = parent / sidecar
            if side_path.is_file():
                shutil.copy2(side_path, dst / sidecar)
        return dst

    def save_pretrained_merged(self, save_directory: str | Path) -> JobResult:
        """Fuse the trained LoRA adapter into base safetensors via ``pmetal fuse``."""
        if self.adapter_path is None:
            raise ValueError("no trained adapter to merge — call train() or grpo() first")
        spec = FuseSpec(
            model=self.model_name,
            lora=self.adapter_path,
            output=str(save_directory),
        )
        return run(spec)

    def save_pretrained_gguf(
        self,
        output_path: str | Path,
        *,
        quantization_method: str | None = None,
        dynamic_quant: bool = False,
    ) -> JobResult:
        """Export the model (with LoRA fused if trained) directly to GGUF.

        When ``dynamic_quant=True``, enables PMetal's KL-calibrated dynamic
        quantization (``kl_calibrate=True``, defaulting ``method`` to
        ``"dynamic"`` when ``quantization_method`` is omitted).
        """
        if quantization_method is None:
            method = "dynamic" if dynamic_quant else "q4_k_m"
        else:
            key = quantization_method.strip().lower()
            method = _GGUF_QUANT_ALIASES.get(key, key)
        payload: dict[str, Any] = {
            "model": self.model_name,
            "output": str(output_path),
            "method": method,
            "lora": self.adapter_path,
        }
        if dynamic_quant:
            payload["kl_calibrate"] = True
        spec = QuantizeSpec.from_dict(payload)
        return run(spec)


@dataclass
class SFTConfig:
    """TRL-style training arguments mapped onto :class:`pmetal.TrainSpec`."""

    output_dir: str = "./output"
    num_train_epochs: int = 1
    max_steps: int | None = None
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    max_seq_length: int | None = None
    lr_scheduler_type: str = "cosine"
    optimizer: str = "adamw"
    weight_decay: float = 0.01
    seed: int | None = None
    auto_fit: bool = False
    qat: str | None = None
    qat_delay: float = 0.0
    warmup_steps: int | None = None
    logging_steps: int | None = None
    save_steps: int | None = None
    diloco_sync_every: int | None = None
    zero_stage: int = 0
    distributed_auto: bool = False
    distributed_peers: str | Sequence[str] | None = None
    stream_layers: bool = False
    tune_vision: bool = False
    tune_projector: bool = True
    tune_language: bool = True
    extra: dict[str, Any] = field(default_factory=dict)

    def to_train_overrides(self) -> dict[str, Any]:
        overrides: dict[str, Any] = {
            "output_dir": self.output_dir,
            "epochs": self.num_train_epochs,
            "batch_size": self.per_device_train_batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "learning_rate": self.learning_rate,
            "lr_schedule": self.lr_scheduler_type,
            "optimizer": self.optimizer,
            "weight_decay": self.weight_decay,
        }
        if self.seed is not None:
            overrides["seed"] = self.seed
        if self.auto_fit:
            overrides["auto_fit"] = True
        if self.max_steps is not None:
            overrides["max_steps"] = self.max_steps
        if self.max_seq_length is not None:
            overrides["max_seq_len"] = self.max_seq_length
        if self.qat is not None:
            overrides["qat"] = self.qat
            overrides["qat_delay"] = self.qat_delay
        if self.warmup_steps is not None:
            overrides["warmup_steps"] = self.warmup_steps
        if self.logging_steps is not None:
            overrides["logging_steps"] = self.logging_steps
        if self.save_steps is not None:
            overrides["save_steps"] = self.save_steps
        if self.diloco_sync_every is not None:
            overrides["diloco_sync_every"] = self.diloco_sync_every
        if self.zero_stage > 0:
            overrides["zero_stage"] = self.zero_stage
        if self.distributed_auto:
            overrides["distributed_auto"] = True
        if self.distributed_peers is not None:
            peers = (
                self.distributed_peers if isinstance(self.distributed_peers, str) else ",".join(self.distributed_peers)
            )
            if peers:
                overrides["distributed_peers"] = peers
        if self.stream_layers:
            overrides["stream_layers"] = True
        if self.tune_vision:
            overrides["tune_vision"] = True
        if not self.tune_projector:
            overrides["tune_projector"] = False
        if not self.tune_language:
            overrides["tune_language"] = False
        overrides.update(self.extra)
        return overrides


class SFTTrainer:
    """TRL-style SFT trainer backed by PMetal's native Apple Silicon training loop."""

    def __init__(
        self,
        *,
        model: FastLanguageModel,
        train_dataset: str | Path | Iterable[Mapping[str, Any]] | Any,
        eval_dataset: str | Path | Iterable[Mapping[str, Any]] | Any | None = None,
        args: SFTConfig | None = None,
        callbacks: Sequence[object] | None = None,
        tokenizer: Any = None,
        processing_class: Any = None,
        formatting_func: Callable[..., Any] | None = None,
        dataset_text_field: str | None = None,
        peft_config: Any = None,
    ) -> None:
        self.model = _apply_peft_config(model, peft_config)
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.args = args or SFTConfig()
        self.callbacks = callbacks
        self.processing_class = processing_class
        self.tokenizer = tokenizer if tokenizer is not None else processing_class
        self.formatting_func = formatting_func
        self.dataset_text_field = dataset_text_field
        self.peft_config = peft_config

    def _prepared_datasets(self) -> tuple[Any, Any, dict[str, Any]]:
        overrides = self.args.to_train_overrides()
        train_ds = _prepare_dataset(
            self.train_dataset,
            formatting_func=self.formatting_func,
            dataset_text_field=self.dataset_text_field,
        )
        eval_ds = (
            _prepare_dataset(
                self.eval_dataset,
                formatting_func=self.formatting_func,
                dataset_text_field=self.dataset_text_field,
            )
            if self.eval_dataset is not None
            else None
        )
        if self.dataset_text_field is not None and isinstance(train_ds, (str, Path)):
            overrides.setdefault("text_column", self.dataset_text_field)
        return train_ds, eval_ds, overrides

    def to_spec(self) -> TrainSpec:
        train_ds, eval_ds, overrides = self._prepared_datasets()
        staged_train = _stage_dataset(train_ds, self.args.output_dir, "train")
        if eval_ds is not None:
            overrides["eval_dataset"] = _stage_dataset(eval_ds, self.args.output_dir, "eval")
        return self.model.to_train_spec(staged_train, **overrides)

    def train(self) -> TrainResult:
        train_ds, eval_ds, overrides = self._prepared_datasets()
        if eval_ds is not None:
            overrides["eval_dataset"] = eval_ds
        return self.model.train(train_ds, callbacks=self.callbacks, **overrides)


class FastVisionModel(FastLanguageModel):
    """Unsloth ``FastVisionModel``-compatible handle for VLM LoRA/QLoRA fine-tuning."""

    @classmethod
    def get_peft_model(
        cls,
        model: FastLanguageModel,
        *,
        r: int = 16,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.0,
        use_rslora: bool = False,
        use_dora: bool = False,
        use_gradient_checkpointing: bool | str = "unsloth",
        random_state: int = 42,
        target_modules: Sequence[str] | None = None,
        finetune_vision_layers: bool = True,
        finetune_language_layers: bool = True,
        finetune_attention_modules: bool = True,
        finetune_mlp_modules: bool = True,
        **extra_train_options: Any,
    ) -> FastLanguageModel:
        """Attach VLM LoRA hyperparameters matching ``unsloth.FastVisionModel.get_peft_model``."""
        if target_modules is None and not (finetune_attention_modules and finetune_mlp_modules):
            selected: list[str] = []
            if finetune_attention_modules:
                selected.extend(_ATTENTION_MODULES)
            if finetune_mlp_modules:
                selected.extend(_MLP_MODULES)
            if not selected:
                raise ValueError("at least one of finetune_attention_modules or finetune_mlp_modules must be True")
            target_modules = selected
        extra_train_options = dict(extra_train_options)
        if finetune_vision_layers:
            extra_train_options.setdefault("tune_vision", True)
        if not finetune_language_layers:
            extra_train_options.setdefault("tune_language", False)
        return super().get_peft_model(
            model,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            use_rslora=use_rslora,
            use_dora=use_dora,
            use_gradient_checkpointing=use_gradient_checkpointing,
            random_state=random_state,
            target_modules=target_modules,
            **extra_train_options,
        )

    def generate(
        self,
        prompt: str | None = None,
        *,
        image: str | Path | None = None,
        images: Sequence[str | Path] | None = None,
        input_ids: Sequence[int] | Any | None = None,
        max_tokens: int | None = None,
        max_new_tokens: int | None = None,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 40,
        do_sample: bool | None = None,
        repetition_penalty: float | None = None,
        stop_tokens: Sequence[int] | None = None,
        seed: int | None = None,
    ) -> str:
        """Generate text, routing image-conditioned requests through ``InferSpec``."""
        image_paths: list[str] = []
        if image is not None:
            image_paths.append(str(image))
        if images is not None:
            image_paths.extend(str(p) for p in images)
        if not image_paths:
            return super().generate(
                prompt,
                input_ids=input_ids,
                max_tokens=max_tokens,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                do_sample=do_sample,
                repetition_penalty=repetition_penalty,
                stop_tokens=stop_tokens,
                seed=seed,
            )
        resolved_max_tokens = (
            max_new_tokens if max_new_tokens is not None else (max_tokens if max_tokens is not None else 256)
        )
        resolved_temp = 0.0 if do_sample is False else temperature
        overrides: dict[str, Any] = {
            "image": image_paths,
            "max_tokens": resolved_max_tokens,
            "temperature": resolved_temp,
            "top_p": top_p,
            "top_k": top_k,
        }
        if repetition_penalty is not None:
            overrides["repetition_penalty"] = repetition_penalty
        if stop_tokens is not None:
            overrides["stop_token"] = list(stop_tokens)
        if seed is not None:
            overrides["seed"] = seed
        spec = self.to_infer_spec(prompt or "", **overrides)
        result = run(spec)
        return result.stdout


FastModel = FastLanguageModel


@dataclass
class GRPOConfig:
    """TRL-style GRPO arguments mapped onto :class:`pmetal.GrpoSpec`."""

    output_dir: str = "./output/grpo"
    num_generations: int = 8
    max_completion_length: int = 512
    max_prompt_length: int | None = None
    learning_rate: float = 5e-6
    beta: float = 0.0
    num_train_epochs: int = 1
    temperature: float = 1.0
    dapo: bool = False
    loss_type: str = "dapo"
    grpo_kv_mode: str | None = None
    seed: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_grpo_overrides(self) -> dict[str, Any]:
        overrides: dict[str, Any] = {
            "output_dir": self.output_dir,
            "num_generations": self.num_generations,
            "max_completion_length": self.max_completion_length,
            "learning_rate": self.learning_rate,
            "beta": self.beta,
            "epochs": self.num_train_epochs,
            "temperature": self.temperature,
            "dapo": self.dapo,
            "loss_type": self.loss_type,
        }
        if self.seed is not None:
            overrides["seed"] = self.seed
        if self.max_prompt_length is not None:
            overrides["max_seq_len"] = self.max_prompt_length
        if self.grpo_kv_mode is not None:
            overrides["grpo_kv_mode"] = self.grpo_kv_mode
        overrides.update(self.extra)
        return overrides


class GRPOTrainer:
    """TRL-style GRPO trainer backed by PMetal's native Apple Silicon RLVR loop."""

    def __init__(
        self,
        *,
        model: FastLanguageModel,
        train_dataset: str | Path | Iterable[Mapping[str, Any]] | Any,
        reward_funcs: Sequence[Callable[..., Sequence[float]]] | None = None,
        reward_weights: Sequence[float] | None = None,
        args: GRPOConfig | None = None,
        callbacks: Sequence[object] | None = None,
        tokenizer: Any = None,
        processing_class: Any = None,
        formatting_func: Callable[..., Any] | None = None,
        peft_config: Any = None,
    ) -> None:
        self.model = _apply_peft_config(model, peft_config)
        self.train_dataset = train_dataset
        self.reward_funcs = reward_funcs
        self.reward_weights = reward_weights
        self.args = args or GRPOConfig()
        self.callbacks = callbacks
        self.processing_class = processing_class
        self.tokenizer = tokenizer if tokenizer is not None else processing_class
        self.formatting_func = formatting_func
        self.peft_config = peft_config

    def _prepared_dataset(self) -> Any:
        return _prepare_dataset(self.train_dataset, formatting_func=self.formatting_func)

    def to_spec(self) -> GrpoSpec:
        staged = _stage_dataset(self._prepared_dataset(), self.args.output_dir, "grpo_train")
        return self.model.to_grpo_spec(staged, **self.args.to_grpo_overrides())

    def train(self) -> GrpoResult:
        return self.model.grpo(
            self._prepared_dataset(),
            reward_funcs=self.reward_funcs,
            reward_weights=self.reward_weights,
            callbacks=self.callbacks,
            **self.args.to_grpo_overrides(),
        )
