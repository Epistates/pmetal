# /// script
# requires-python = ">=3.11"
# dependencies = ["torch==2.16.0","peft==0.22.0","transformers==4.57.6"]
# ///
"""Exercise PMetal CLI exports against PEFT and llama.cpp, using local synthetic weights."""

import argparse
import copy
import json
import subprocess
import tempfile
import time
from pathlib import Path

import torch
from peft import PeftModel
from safetensors.torch import load_file
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast


def fixture(root):
    torch.manual_seed(42)
    corpus = [
        "the red fox jumps over the moon",
        "the apple is red and the moon is blue",
    ] * 8
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(
        corpus,
        trainers.BpeTrainer(
            show_progress=False,
            vocab_size=288,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=["<pad>", "<s>", "</s>"],
        ),
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok, bos_token="<s>", eos_token="</s>", pad_token="<pad>"
    )
    model = LlamaForCausalLM(
        LlamaConfig(
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=len(tokenizer),
            max_position_embeddings=512,
            pad_token_id=0,
        )
    ).eval()
    model.save_pretrained(root / "base")
    tokenizer.save_pretrained(root / "base")
    (root / "data.jsonl").write_text(
        "".join(json.dumps({"text": t}) + "\n" for t in corpus)
    )
    return model, tokenizer(corpus[:2], padding=True, return_tensors="pt").input_ids


def run(root, cli):
    model, ids = fixture(root)
    subprocess.run(
        [
            cli,
            "train",
            "-m",
            root / "base",
            "-d",
            root / "data.jsonl",
            "-o",
            root / "adapter",
            "--max-steps",
            "3",
            "--batch-size",
            "2",
            "--max-seq-len",
            "64",
            "--lora-r",
            "4",
            "--lora-alpha",
            "8",
            "--lora-targets",
            "q_proj,v_proj",
            "--learning-rate",
            "0.001",
            "--no-sequence-packing",
        ],
        check=True,
    )
    subprocess.run(
        [
            cli,
            "quantize",
            "--model",
            root / "base",
            "--output",
            root / "base.gguf",
            "--method",
            "q8_0",
        ],
        check=True,
    )
    with torch.inference_mode():
        check_gguf(root, model)
        check_adapter(root, model, ids)


def check_adapter(root, model, ids):
    weights = load_file(root / "adapter" / "adapter_model.safetensors")
    reference = copy.deepcopy(model)
    for layer in range(2):
        for proj in ("q_proj", "v_proj"):
            name = f"model.layers.{layer}.self_attn.{proj}"
            prefix = f"base_model.model.{name}.lora_"
            a, b = (weights.pop(prefix + side + ".weight").float() for side in "AB")
            if a.shape[0] != 4 or not b.any():
                raise AssertionError(f"missing trained rank-4 update for {name}")
            reference.get_submodule(name).weight.add_(2 * (b @ a))
    if weights:
        raise AssertionError(f"unexpected adapter keys: {list(weights)}")
    expected = reference(ids).logits
    if torch.allclose(expected, model(ids).logits):
        raise AssertionError("training had no effect")
    adapted = PeftModel.from_pretrained(model, root / "adapter").eval()
    torch.testing.assert_close(adapted(ids).logits, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(adapted.merge_and_unload()(ids).logits, expected)
    print("PEFT active and merged logits match explicit low-rank updates")


def check_gguf(root, model):
    # A private Unix socket avoids exposing a network listener.
    sock = root / "test.sock"

    def request(path, **payload):
        return json.loads(
            subprocess.check_output(
                [
                    "curl",
                    "-q",
                    "-fsS",
                    "--max-time",
                    "15",
                    "--unix-socket",
                    sock,
                    "-H",
                    "Content-Type: application/json",
                    "-d",
                    json.dumps(payload),
                    "http://localhost/" + path,
                ]
            )
        )

    with subprocess.Popen(
        [
            "llama-server",
            "--host",
            sock,
            "-m",
            root / "base.gguf",
            "-ngl",
            "0",
            "-c",
            "512",
            "-np",
            "1",
        ]
    ) as server:
        try:
            for _ in range(300):
                if server.poll() is not None:
                    raise RuntimeError("llama-server exited during startup")
                if sock.exists() and (
                    subprocess.run(
                        [
                            "curl",
                            "-q",
                            "-fs",
                            "--max-time",
                            "1",
                            "--unix-socket",
                            sock,
                            "http://localhost/health",
                        ],
                        check=False,
                        stdout=subprocess.DEVNULL,
                    ).returncode
                    == 0
                ):
                    break
                time.sleep(0.1)
            else:
                raise TimeoutError("llama-server did not become ready")
            prompt = "the red fox"
            tokenizer = PreTrainedTokenizerFast.from_pretrained(root / "base")
            ids = tokenizer.encode(prompt)
            exported = request("tokenize", content=prompt, add_special=True)["tokens"]
            if exported != ids:
                raise AssertionError((exported, ids))
            actual = request(
                "completion",
                prompt=prompt,
                temperature=0,
                return_tokens=True,
                n_predict=4,
            )["tokens"]
            expected = []
            for _ in range(4):
                logits = model(torch.tensor([ids + expected])).logits
                expected.append(logits[0, -1].argmax().item())
            if actual != expected:
                raise AssertionError((actual, expected))
            print(
                f"llama.cpp Q8_0 tokenizer and greedy IDs match Transformers: {actual}"
            )
        finally:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pmetal", default="pmetal")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        run(Path(work), args.pmetal)
