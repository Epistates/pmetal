# /// script
# requires-python = ">=3.12"
# dependencies = ["peft==0.22.0", "torch==2.16.0", "transformers==5.27.1", "safetensors==0.8.0"]
# ///
"""Run both directions of the tiny Llama adapter test with uv run --python 3.12 scripts/check_peft_interop.py."""

import os
import subprocess
import tempfile
from copy import deepcopy
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import LlamaConfig, LlamaForCausalLM

VARIANTS = ("lora", "rslora", "dora")


@torch.no_grad()
def check(root: Path) -> None:
    torch.manual_seed(42)
    torch.set_num_threads(1)
    ids = ((torch.arange(24) * 7 + 3) % 256).unsqueeze(0)
    base = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=512,
            rms_norm_eps=1e-6,
            tie_word_embeddings=False,
        )
    ).eval()
    base.save_pretrained(root / "base")
    baseline = base(ids).logits
    for variant in VARIANTS:
        config = LoraConfig(
            r=8,
            lora_alpha=24,
            target_modules="all-linear",
            task_type="CAUSAL_LM",
            use_dora=variant == "dora",
            use_rslora=variant == "rslora",
        )
        model = get_peft_model(deepcopy(base), config).eval()
        for param in model.parameters():
            if param.requires_grad:
                param.normal_(0, 0.03)
        logits = model(ids).logits
        if (logits - baseline).abs().max().item() <= 0.01:
            raise AssertionError(f"{variant} did not change the base model enough")
        model.save_pretrained(root / variant)
        save_file({"logits": logits}, root / variant / "logits.safetensors")

    subprocess.run(
        [
            "cargo",
            "test",
            "--locked",
            "--profile",
            "ci",
            "-p",
            "pmetal-lora",
            "--test",
            "integration",
            "--",
            "peft_interop::oracle_agrees_with_peft",
            "--ignored",
            "--exact",
            "--nocapture",
        ],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "PMETAL_PEFT_ORACLE": str(root)},
        check=True,
    )
    for variant in VARIANTS:
        path = root / f"rust_{variant}"
        restored = PeftModel.from_pretrained(deepcopy(base), path).eval()
        logits = restored(ids).logits
        original = load_file(root / variant / "logits.safetensors")["logits"]
        torch.testing.assert_close(logits, original, atol=1e-6, rtol=0)
        rust = load_file(path / "logits.safetensors")["logits"]
        torch.testing.assert_close(logits, rust, atol=1e-5, rtol=0)
        print(
            f"{variant} round trip max absolute error {(logits - original).abs().max().item():.3e}"
        )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        check(Path(directory))
