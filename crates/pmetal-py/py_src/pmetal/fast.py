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
import shutil
from collections.abc import Callable, Sequence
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
    Model,
    QuantizeSpec,
    Tokenizer,
    Trainer,
    TrainResult,
    TrainSpec,
    infer,
)

# Map common Unsloth/GGUF quantization method aliases to PMetal QuantizeSpec methods.
_GGUF_QUANT_ALIASES: dict[str, str] = {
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
        extra_train_options: dict[str, Any] | None = None,
    ) -> None:
        self.model_name = model_name
        self.max_seq_length = max_seq_length
        self.quantization = quantization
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
        self.extra_train_options: dict[str, Any] = dict(extra_train_options or {})
        self._inference_mode = False
        self._loaded_model: Model | None = None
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
        qat: str | None = None,
        qat_delay: float = 0.0,
        auto_fit: bool = False,
        load_tokenizer: bool = True,
        **extra_train_options: Any,
    ) -> tuple[FastLanguageModel, Tokenizer | None]:
        """Configure a model handle and optionally load its tokenizer.

        Mirrors ``unsloth.FastLanguageModel.from_pretrained`` while routing
        directly to PMetal's native Apple Silicon Metal/MLX backend.
        """
        _ = dtype  # PMetal automatically selects optimal BF16/FP16 on Apple Silicon
        resolved_quant = _resolve_quantization(load_in_4bit, load_in_8bit, quantization)
        handle = cls(
            model_name=model_name,
            max_seq_length=max_seq_length,
            quantization=resolved_quant,
            qat=qat,
            qat_delay=qat_delay,
            auto_fit=auto_fit,
            extra_train_options=extra_train_options,
        )
        tokenizer: Tokenizer | None = None
        if load_tokenizer:
            model_path = Path(model_name)
            if not model_path.is_dir():
                from .pmetal import PMetalError, download_model

                with contextlib.suppress(PMetalError, OSError):
                    cached = download_model(model_name, offline=True)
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

    @classmethod
    def for_training(cls, model: FastLanguageModel) -> FastLanguageModel:
        """Switch ``model`` back to training mode and release cached inference weights."""
        model._inference_mode = False
        model._loaded_model = None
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

    def train(
        self,
        dataset: str,
        *,
        callbacks: Sequence[object] | None = None,
        **overrides: Any,
    ) -> TrainResult:
        """Run SFT / LoRA / QLoRA / QAT fine-tuning in-process."""
        spec = self.to_train_spec(dataset, **overrides)
        trainer = Trainer(spec)
        if callbacks:
            for cb in callbacks:
                trainer.add_callback(cb)
        result = trainer.train()
        self.adapter_path = _resolve_adapter_path(spec.output_dir)
        self._loaded_model = None
        return result

    def grpo(
        self,
        dataset: str,
        *,
        reward_funcs: Sequence[Callable[..., Sequence[float]]] | None = None,
        reward_weights: Sequence[float] | None = None,
        callbacks: Sequence[object] | None = None,
        **overrides: Any,
    ) -> GrpoResult:
        """Run GRPO / DAPO / GSPO reasoning reinforcement learning in-process."""
        spec = self.to_grpo_spec(dataset, **overrides)
        result = GrpoTrainer(spec, reward_funcs, reward_weights, callbacks).train()
        self.adapter_path = _resolve_adapter_path(spec.output_dir)
        self._loaded_model = None
        return result

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 40,
        seed: int | None = None,
    ) -> str:
        """Generate text using PMetal's native Apple Silicon inference engine."""
        if self.adapter_path is not None:
            return infer(
                self.model_name,
                prompt,
                lora=self.adapter_path,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=seed,
            )
        if self._loaded_model is None:
            self._loaded_model = Model.load(self.model_name)
        cfg = GenerationConfig(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
        )
        return self._loaded_model.generate(prompt, cfg)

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
        quantization_method: str = "q4_k_m",
    ) -> JobResult:
        """Export the model (with LoRA fused if trained) directly to GGUF."""
        key = quantization_method.strip().lower()
        method = _GGUF_QUANT_ALIASES.get(key, key)
        spec = QuantizeSpec.from_dict(
            {
                "model": self.model_name,
                "output": str(output_path),
                "method": method,
                "lora": self.adapter_path,
            }
        )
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
        overrides.update(self.extra)
        return overrides


class SFTTrainer:
    """TRL-style SFT trainer backed by PMetal's native Apple Silicon training loop."""

    def __init__(
        self,
        *,
        model: FastLanguageModel,
        train_dataset: str,
        eval_dataset: str | None = None,
        args: SFTConfig | None = None,
        callbacks: Sequence[object] | None = None,
    ) -> None:
        self.model = model
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.args = args or SFTConfig()
        self.callbacks = callbacks

    def to_spec(self) -> TrainSpec:
        overrides = self.args.to_train_overrides()
        if self.eval_dataset is not None:
            overrides["eval_dataset"] = self.eval_dataset
        return self.model.to_train_spec(self.train_dataset, **overrides)

    def train(self) -> TrainResult:
        overrides = self.args.to_train_overrides()
        if self.eval_dataset is not None:
            overrides["eval_dataset"] = self.eval_dataset
        return self.model.train(self.train_dataset, callbacks=self.callbacks, **overrides)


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
        train_dataset: str,
        reward_funcs: Sequence[Callable[..., Sequence[float]]] | None = None,
        reward_weights: Sequence[float] | None = None,
        args: GRPOConfig | None = None,
        callbacks: Sequence[object] | None = None,
    ) -> None:
        self.model = model
        self.train_dataset = train_dataset
        self.reward_funcs = reward_funcs
        self.reward_weights = reward_weights
        self.args = args or GRPOConfig()
        self.callbacks = callbacks

    def to_spec(self) -> GrpoSpec:
        return self.model.to_grpo_spec(self.train_dataset, **self.args.to_grpo_overrides())

    def train(self) -> GrpoResult:
        return self.model.grpo(
            self.train_dataset,
            reward_funcs=self.reward_funcs,
            reward_weights=self.reward_weights,
            callbacks=self.callbacks,
            **self.args.to_grpo_overrides(),
        )
