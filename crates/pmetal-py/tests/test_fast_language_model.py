"""Unit tests for the Unsloth / TRL-compatible ``FastLanguageModel`` facade."""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import pmetal
import pytest
from pmetal import (
    FastLanguageModel,
    FastModel,
    FastVisionModel,
    GRPOConfig,
    GRPOTrainer,
    SFTConfig,
    SFTTrainer,
)


def test_fast_language_model_qlora_and_peft_to_train_spec() -> None:
    model, tok = FastLanguageModel.from_pretrained(
        "Qwen/Qwen3-0.6B",
        max_seq_length=1024,
        load_in_4bit=True,
        load_tokenizer=False,
    )
    assert tok is None
    assert model.quantization == "nf4"

    model = FastLanguageModel.get_peft_model(
        model,
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        use_rslora=True,
        use_dora=False,
        target_modules=["q_proj", "v_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=123,
    )
    trainer = SFTTrainer(
        model=model,
        train_dataset="train.jsonl",
        eval_dataset="eval.jsonl",
        args=SFTConfig(
            output_dir="./out/sft",
            num_train_epochs=2,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            learning_rate=1e-4,
            optimizer="adamw_8bit",
            auto_fit=True,
            qat="nvfp4",
            qat_delay=0.25,
            diloco_sync_every=50,
            distributed_peers=["192.168.1.10:52416", "192.168.1.11:52416"],
        ),
    )
    spec = trainer.to_spec()
    assert spec.model == "Qwen/Qwen3-0.6B"
    assert spec.dataset == "train.jsonl"
    assert spec.eval_dataset == "eval.jsonl"
    assert spec.max_seq_len == 1024
    assert spec.quantization == "nf4"
    assert spec.lora_r == 32
    assert spec.lora_alpha == 64.0
    assert spec.rslora is True
    assert spec.dora is False
    assert spec.lora_targets == ["q_proj", "v_proj"]
    assert spec.no_gradient_checkpointing is False
    assert spec.epochs == 2
    assert spec.batch_size == 2
    assert spec.gradient_accumulation_steps == 4
    assert spec.optimizer == "adamw_8bit"
    assert spec.auto_fit is True
    assert spec.qat == "nvfp4"
    assert spec.qat_delay == pytest.approx(0.25)
    assert spec.diloco_sync_every == 50
    assert spec.distributed_peers == "192.168.1.10:52416,192.168.1.11:52416"
    # SFTConfig(seed=None) must preserve get_peft_model(..., random_state=123).
    assert spec.seed == 123

    # String distributed_peers is also accepted directly.
    str_spec = SFTTrainer(
        model=model,
        train_dataset="train.jsonl",
        args=SFTConfig(distributed_peers="10.0.0.1:52416,10.0.0.2:52416"),
    ).to_spec()
    assert str_spec.distributed_peers == "10.0.0.1:52416,10.0.0.2:52416"


def test_fast_language_model_grpo_trainer_spec() -> None:
    model, _ = FastLanguageModel.from_pretrained(
        "Qwen/Qwen3-0.6B",
        max_seq_length=512,
        load_tokenizer=False,
    )
    model = FastLanguageModel.get_peft_model(model, r=8, lora_alpha=16)

    grpo_trainer = GRPOTrainer(
        model=model,
        train_dataset="prompts.jsonl",
        args=GRPOConfig(
            output_dir="./out/grpo",
            num_generations=4,
            max_completion_length=256,
            beta=0.02,
            dapo=True,
            temperature=0.8,
        ),
    )
    spec = grpo_trainer.to_spec()
    assert spec.model == "Qwen/Qwen3-0.6B"
    assert spec.dataset == "prompts.jsonl"
    assert spec.num_generations == 4
    assert spec.max_completion_length == 256
    assert spec.beta == pytest.approx(0.02)
    assert spec.dapo is True
    assert spec.lora_r == 8


def test_save_pretrained_and_gguf_export(tmp_path: Path) -> None:
    model, _ = FastLanguageModel.from_pretrained(
        "Qwen/Qwen3-0.6B",
        load_tokenizer=False,
    )
    with pytest.raises(ValueError, match="no trained adapter"):
        model.save_pretrained(tmp_path / "exported")

    model.adapter_path = str(tmp_path / "does_not_exist.safetensors")
    with pytest.raises(FileNotFoundError):
        model.save_pretrained(tmp_path / "missing")

    # Simulate a completed training output directory with PEFT adapter + manifest.
    train_out = tmp_path / "run_out"
    train_out.mkdir()
    adapter = train_out / "adapter_model.safetensors"
    adapter.write_bytes(b"weights")
    (train_out / "run_manifest.json").write_text('{"schema_version":1}\n', encoding="utf-8")
    model.adapter_path = str(adapter)

    saved = model.save_pretrained(tmp_path / "copied")
    assert (saved / "adapter_model.safetensors").read_bytes() == b"weights"
    assert (saved / "run_manifest.json").is_file()

    # Verify save_pretrained_gguf resolves Unsloth alias -> QuantizeSpec.
    with mock.patch("pmetal.fast.run") as mock_run:
        mock_run.return_value = mock.sentinel.job_result
        res = model.save_pretrained_gguf(tmp_path / "out.gguf", quantization_method="fast_quantized")
        assert res is mock.sentinel.job_result
        (spec,) = mock_run.call_args.args
        assert isinstance(spec, pmetal.QuantizeSpec)
        assert spec.method == "q4_k_m"
        assert spec.lora == str(adapter)


def test_from_pretrained_loads_local_tokenizer(tiny_model: Path) -> None:
    model, tok = FastLanguageModel.from_pretrained(str(tiny_model), load_tokenizer=True)
    assert isinstance(tok, pmetal.Tokenizer)
    assert model.tokenizer is tok
    assert tok.vocab_size > 0


def test_generate_uses_model_load_or_infer_for_adapter(tmp_path: Path) -> None:
    model, _ = FastLanguageModel.from_pretrained("Qwen/Qwen3-0.6B", load_tokenizer=False)

    fake_model = mock.MagicMock()
    fake_model.generate.return_value = "base output"
    with mock.patch("pmetal.fast.Model.load", return_value=fake_model) as mock_load:
        out = model.generate("hello", max_tokens=16, temperature=0.0, seed=7)
        assert out == "base output"
        mock_load.assert_called_once_with("Qwen/Qwen3-0.6B")
        assert fake_model.generate.call_args.args[0] == "hello"

    adapter = str(tmp_path / "adapter_model.safetensors")
    model.adapter_path = adapter
    with mock.patch("pmetal.fast.infer", return_value="lora output") as mock_infer:
        out = model.generate("hello", max_tokens=16, temperature=0.5, top_p=0.9, top_k=20, seed=3)
        assert out == "lora output"
        mock_infer.assert_called_once_with(
            "Qwen/Qwen3-0.6B",
            "hello",
            lora=adapter,
            max_tokens=16,
            temperature=0.5,
            top_p=0.9,
            top_k=20,
            seed=3,
        )


def test_fast_vision_model_and_in_memory_dataset_staging(tmp_path: Path) -> None:
    assert FastModel is FastLanguageModel

    model, _ = FastVisionModel.from_pretrained(
        "Qwen/Qwen3.5-4B",
        max_seq_length=1024,
        load_in_4bit=True,
        load_tokenizer=False,
    )
    model = FastVisionModel.get_peft_model(
        model,
        r=8,
        lora_alpha=16,
        finetune_vision_layers=True,
        finetune_language_layers=False,
    )
    assert model.extra_train_options["tune_vision"] is True
    assert model.extra_train_options["tune_language"] is False

    # list[dict] staging
    rows = [{"text": "hello world"}, {"text": "apple silicon"}]
    out_dir = tmp_path / "staged_list"
    trainer = SFTTrainer(
        model=model,
        train_dataset=rows,
        args=SFTConfig(
            output_dir=str(out_dir),
            stream_layers=True,
            tune_vision=True,
            tune_projector=False,
            tune_language=False,
        ),
    )
    overrides = trainer.args.to_train_overrides()
    assert overrides["stream_layers"] is True
    assert overrides["tune_vision"] is True
    assert overrides["tune_projector"] is False
    assert overrides["tune_language"] is False

    # Duck-typed HuggingFace Dataset (.to_json) staging for GRPO
    class FakeHFDataset:
        def to_json(self, path: str) -> None:
            Path(path).write_text(json.dumps({"prompt": "2+2?"}) + "\n", encoding="utf-8")

    grpo_out = tmp_path / "staged_hf"
    with pytest.warns(UserWarning, match="SFT-only.*quantization='nf4'"):
        grpo_spec = GRPOTrainer(
            model=model,
            train_dataset=FakeHFDataset(),
            args=GRPOConfig(output_dir=str(grpo_out)),
        ).to_spec()
    assert Path(grpo_spec.dataset).is_file()
    assert "2+2?" in Path(grpo_spec.dataset).read_text(encoding="utf-8")

    # Verify list[dict] staging works when calling SFTTrainer.to_spec() cleanly
    plain_model, _ = FastLanguageModel.from_pretrained("Qwen/Qwen3-0.6B", load_tokenizer=False)
    sft_spec = SFTTrainer(
        model=plain_model,
        train_dataset=rows,
        args=SFTConfig(output_dir=str(out_dir)),
    ).to_spec()
    staged_lines = Path(sft_spec.dataset).read_text(encoding="utf-8").splitlines()
    assert len(staged_lines) == 2
    assert json.loads(staged_lines[0]) == {"text": "hello world"}


def test_native_chat_template_is_immutable_and_maps_roles(tiny_model: Path) -> None:
    original = pmetal.Tokenizer.from_pretrained(tiny_model)
    before = original.chat_template
    configured = pmetal.get_chat_template(original, "qwen3", mapping={"human": "user"})
    assert original.chat_template == before
    assert configured is not original
    messages = [{"role": "human", "content": "hello"}]
    text = configured.apply_chat_template(messages, add_generation_prompt=True)
    assert text == "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"
    assert messages[0]["role"] == "human"
    assert configured.encode("hello") == original.encode("hello")


def test_native_chat_template_prefers_checkpoint(tiny_model: Path, tmp_path: Path) -> None:
    (tmp_path / "tokenizer.json").write_bytes((tiny_model / "tokenizer.json").read_bytes())
    source = "{{ messages[0].content }}{% if enable_thinking %} think{% endif %}"
    (tmp_path / "chat_template.jinja").write_text(source)
    tokenizer = pmetal.get_chat_template(pmetal.Tokenizer.from_pretrained(tmp_path))
    assert tokenizer.chat_template == source
    assert tokenizer.apply_chat_template([{"role": "user", "content": "hi"}], enable_thinking=True) == "hi think"
    with pytest.raises(pmetal.TokenizerError):
        tokenizer.apply_chat_template([{"content": "missing role"}])


def test_checkpoint_tool_template_and_named_tokens(tiny_model: Path, tmp_path: Path) -> None:
    (tmp_path / "tokenizer.json").write_bytes((tiny_model / "tokenizer.json").read_bytes())
    (tmp_path / "tokenizer_config.json").write_text('{"extra_special_tokens":{"image_token":"<img>"}}')
    (tmp_path / "chat_template.jinja").write_text("default{{ image_token }}")
    (tmp_path / "chat_templates").mkdir()
    (tmp_path / "chat_templates/tool_use.jinja").write_text("tools={{ tools|length }}{{ image_token }}")
    tokenizer = pmetal.get_chat_template(pmetal.Tokenizer.from_pretrained(tmp_path))
    messages = [{"role": "user", "content": "hi"}]
    assert tokenizer.apply_chat_template(messages) == "default<img>"
    assert tokenizer.apply_chat_template(messages, tools=[]) == "tools=0<img>"
    assert tokenizer.apply_chat_template(messages, tools=[{}], image_token="<pic>") == "tools=1<pic>"
    assert tokenizer.with_chat_template("custom").apply_chat_template(messages, tools=[]) == "custom"
