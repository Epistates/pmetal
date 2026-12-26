"""Generate the offline Glimmer image and video regression fixture with Transformers 5.25.1."""

import json
from pathlib import Path

import torch
from PIL import Image
from safetensors.torch import save_file
from transformers.models.muse_glimmer.configuration_muse_glimmer import (
    MuseGlimmerVisionConfig,
)
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerVisionModel,
)

torch.manual_seed(11)
root = (
    Path(__file__).resolve().parents[1]
    / "crates/pmetal-models/tests/fixtures/glimmer-vision"
)
root.mkdir(exist_ok=True)
v = {
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_attention_heads": 2,
    "num_hidden_layers": 2,
    "layer_types": ["window_attention", "full_attention"],
    "hidden_act": "gelu",
    "patch_temporal": 2,
    "patch_size": 14,
    "merge_size": 2,
    "pos_emb_height": 4,
    "pos_emb_width": 4,
    "layer_norm_eps": 1e-5,
    "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
}
cfg = {
    "vision_config": v,
    "text_config": {"hidden_size": 32, "rms_norm_eps": 1e-5},
    "projector_hidden_size": 16,
    "projector_hidden_act": "gelu",
    "out_hidden_size": 64,
    "image_token_id": 30,
    "video_token_id": 31,
}
(root / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
video_processor = {
    "do_convert_rgb": True,
    "do_normalize": True,
    "do_rescale": True,
    "do_resize": True,
    "do_sample_frames": True,
    "fps": 2.0,
    "image_mean": [0.5] * 3,
    "image_std": [0.5] * 3,
    "max_video_frame_tokens": 256,
    "merge_size": v["merge_size"],
    "num_frames": 600,
    "patch_size": v["patch_size"],
    "resample": int(Image.Resampling.LANCZOS),
    "rescale_factor": 1 / 255,
    "return_metadata": True,
    "temporal_patch_size": v["patch_temporal"],
    "video_processor_type": "MuseGlimmerVideoProcessor",
    "video_compression_ratio": 4,
}
(root / "processor_config.json").write_text(
    json.dumps({"video_processor": video_processor}, indent=2) + "\n"
)
model = MuseGlimmerVisionModel(
    MuseGlimmerVisionConfig(**v, attn_implementation="eager")
).eval()
a = torch.nn.Linear(64, 16, bias=False)
b = torch.nn.Linear(16, 16, bias=False)
p = torch.nn.Linear(16, 32, bias=False)
weights = {"vision_tower." + k: t for k, t in model.state_dict().items()}
weights.update(
    {
        "vision_adapter.fc1.weight": a.weight,
        "vision_adapter.fc2.weight": b.weight,
        "vision_projection.weight": p.weight,
    }
)
save_file(weights, root / "model.safetensors")
with torch.no_grad():
    # Non-square resize, partial attention windows and two identical temporal frames.
    rgb = Image.frombytes(
        "RGB", (106, 76), bytes((i * 37) % 256 for i in range(106 * 76 * 3))
    )
    img = rgb.resize((112, 84), Image.Resampling.LANCZOS)
    x = (
        torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8).float() / 127.5
        - 1
    )
    x = x.view(6, 14, 8, 14, 3).permute(0, 2, 4, 1, 3).reshape(48, 588).repeat(1, 2)
    y = model(pixel_values=x, grid_thw=torch.tensor([[1, 6, 8]])).last_hidden_state
    y = p(torch.nn.functional.gelu(b(torch.nn.functional.gelu(a(y)))))
    y = torch.nn.functional.rms_norm(y, [32], eps=1e-5)
    frames = []
    for frame in range(4):
        pixels = bytes((i * 37 + 61 * frame) % 256 for i in range(106 * 76 * 3))
        resized = Image.frombytes("RGB", (106, 76), pixels).resize(
            (112, 84), Image.Resampling.LANCZOS
        )
        frames.append(
            torch.frombuffer(bytearray(resized.tobytes()), dtype=torch.uint8).float()
            / 127.5
            - 1
        )
    video = (
        torch.stack(frames)
        .view(2, 2, 6, 14, 8, 14, 3)
        .permute(0, 2, 4, 1, 6, 3, 5)
        .reshape(96, 1176)
    )
    vout = model(
        pixel_values=video, grid_thw=torch.tensor([[2, 6, 8]])
    ).last_hidden_state
    vout = p(torch.nn.functional.gelu(b(torch.nn.functional.gelu(a(vout)))))
    vout = torch.nn.functional.rms_norm(vout, [32], eps=1e-5)
    save_file({"input": x, "output": y, "video": vout}, root / "reference.safetensors")
    print(y.shape)
