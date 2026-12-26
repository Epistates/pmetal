"""Compute a float32 Glimmer icon reference from a local affine MLX checkpoint.

Pass the checkpoint directory and an output safetensors path. Requires
Transformers 5.25.1, PyTorch, safetensors and Pillow. No model downloads.
"""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
from transformers.models.muse_glimmer.configuration_muse_glimmer import (
    MuseGlimmerVisionConfig,
)
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerVisionModel,
    MuseGlimmerVisionRotaryEmbedding,
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("checkpoint", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
root = args.checkpoint
cfg = json.loads((root / "config.json").read_text())
idx = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
v = cfg["vision_config"]
c = MuseGlimmerVisionConfig(**v, attn_implementation="eager")
with torch.device("meta"):
    m = MuseGlimmerVisionModel(c)

m.rotary_emb = MuseGlimmerVisionRotaryEmbedding(c)


def read(k):
    with safe_open(root / idx[k], framework="pt") as f:
        return f.get_tensor(k)


def weight(k):
    x = read(k)
    if x.dtype != torch.uint32:
        return x.float()
    p = k[:-7]
    q = cfg["quantization"][p]
    if q["mode"] != "affine":
        raise ValueError(f"Expected affine projection at {p}")
    bits = q["bits"]
    s = read(p + ".scales").float()
    b = read(p + ".biases").float()
    groups = (x.int().unsqueeze(-1) >> torch.arange(0, 32, bits)) & ((1 << bits) - 1)
    return (groups.reshape(*s.shape, -1) * s[..., None] + b[..., None]).flatten(1)


with torch.no_grad():
    for key, prev in list(m.named_parameters()):
        module, name = key.rsplit(".", 1)
        x = weight("vision_tower." + key)
        assert x.shape == prev.shape
        setattr(
            m.get_submodule(module), name, torch.nn.Parameter(x, requires_grad=False)
        )
    print("loaded", flush=True)
    im = (
        Image.open(
            Path(__file__).resolve().parents[1]
            / "crates/pmetal-gui/src-tauri/icons/128x128.png"
        )
        .convert("RGB")
        .resize((112, 112), Image.Resampling.LANCZOS)
    )
    x = torch.frombuffer(bytearray(im.tobytes()), dtype=torch.uint8).float() / 127.5 - 1
    x = x.view(8, 14, 8, 14, 3).permute(0, 2, 4, 1, 3).reshape(64, 588).repeat(1, 2)
    y = m.eval()(pixel_values=x, grid_thw=torch.tensor([[1, 8, 8]])).last_hidden_state
    for k in ["vision_adapter.fc1", "vision_adapter.fc2", "vision_projection"]:
        y = torch.nn.functional.linear(y, weight(k + ".weight"))
        if "adapter" in k:
            y = torch.nn.functional.gelu(y)
    y = torch.nn.functional.rms_norm(y, [6656], eps=1e-5)
    if not torch.isfinite(y).all():
        raise ValueError("Non-finite reference")
    save_file({"ref": y}, args.output)
