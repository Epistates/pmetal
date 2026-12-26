"""Create a small MiniMax M3 sparse text checkpoint and independent MLX-LM logits."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten
from mlx_lm.models.minimax_m3_vl import Model, ModelArgs


def released_projection(shard, src, shape):
    """Read just layer 14 expert 0 from shard 1 of the pinned M3.1 release."""
    with shard.open("rb") as f:
        length = int.from_bytes(f.read(8), "little")
        if length > 128 * 1024 * 1024:
            raise ValueError("invalid safetensors header size")
        header = json.loads(f.read(length))
        base = f"language_model.model.layers.14.block_sparse_moe.experts.0.{src}"

        def read(suffix, dtype, dims, storage):
            info = header[f"{base}.{suffix}"]
            start, end = info["data_offsets"]
            count = int(np.prod(dims))
            if (
                info["dtype"] != dtype
                or info["shape"] != dims
                or end - start != count * np.dtype(storage).itemsize
            ):
                raise ValueError(f"invalid {base}.{suffix}")
            f.seek(8 + length + start)
            return mx.array(np.fromfile(f, dtype=storage, count=count).reshape(dims))

        rows, cols = shape
        return (
            read("weight_packed", "U8", [rows, cols // 2], np.uint8),
            read("weight_scale", "F8_E4M3", [rows, cols // 16], np.uint8),
            read("weight_global_scale", "F32", [], "<f4"),
        )


def mixed_weights(model, weights, shard):
    """Reconstruct dense reference weights directly from the stored codes."""
    raw, dense = {}, {}
    codes = mx.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    table = mx.concatenate([codes, -codes])
    for name, w in weights.items():
        if ".switch_mlp." in name:
            owner, proj = name.split(".switch_mlp.")
            src = {"gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"}[
                proj.split(".")[0]
            ]
            experts = []
            for e, matrix in enumerate(w):
                base = f"{owner}.experts.{e}.{src}"
                if shard:
                    payload, scale, divisor = released_projection(
                        shard, src, matrix.shape
                    )
                else:
                    divisor = mx.array(float(5000 + 1700 * e + 80 * int(src[1])))
                    packed, scale = mx.quantize(matrix * divisor, mode="nvfp4")
                    payload = packed.view(mx.uint8)
                raw[base + ".weight_packed"] = payload
                raw[base + ".weight_scale"] = scale
                raw[base + ".weight_global_scale"] = divisor
                raw[base + ".input_global_scale"] = mx.array(1.0)
                indices = mx.stack([payload & 15, payload >> 4], axis=-1)
                groups = table[indices].reshape(*scale.shape, 16)
                factors = mx.from_fp8(scale, dtype=mx.float32) / divisor
                experts.append((groups * factors[..., None]).reshape(matrix.shape))
            dense[name] = mx.stack(experts)
        elif name.endswith("_proj.weight"):
            packed, scale = mx.quantize(w, mode="mxfp8")
            payload = packed.view(mx.uint8)
            raw[name] = payload
            raw[name + "_scale_inv"] = scale
            groups = mx.from_fp8(payload, dtype=mx.float32).reshape(*scale.shape, 32)
            factors = mx.power(2.0, scale.astype(mx.float32) - 127)
            dense[name] = (groups * factors[..., None]).reshape(w.shape)
        else:
            dense[name] = raw[name] = w
    model.load_weights(list(dense.items()))
    return raw


def save_mixed(directory, weights):
    # MLX exposes FP8 as bytes. Restore the release's safetensors dtype tags
    # and split the scales from their payloads to exercise sharded reads.
    index = {}
    for i in range(2):
        path = directory / f"model-{i}.safetensors"
        shard = {k: v for k, v in weights.items() if ("scale" in k) == bool(i)}
        mx.save_safetensors(str(path), shard)
        data = path.read_bytes()
        end = 8 + int.from_bytes(data[:8], "little")
        header = json.loads(data[8:end])
        for key in shard:
            index[key] = path.name
            if key.endswith(("_proj.weight", ".weight_scale")):
                header[key]["dtype"] = "F8_E4M3"
        encoded = json.dumps(header).encode()
        encoded += b" " * (-len(encoded) % 8)
        path.write_bytes(len(encoded).to_bytes(8, "little") + encoded + data[end:])
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": index})
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    encoding = parser.add_mutually_exclusive_group()
    encoding.add_argument("--quantize", action="store_true")
    encoding.add_argument("--mixed", action="store_true")
    encoding.add_argument(
        "--expert-shard",
        type=Path,
        help="use one full-width expert from the first MiniMax M3.1 Flash shard",
    )
    sizes = parser.add_mutually_exclusive_group()
    sizes.add_argument(
        "--release-blocks",
        action="store_true",
        help="use the published block budget and head width",
    )
    sizes.add_argument(
        "--tiled", action="store_true", help="cross a prefill tile boundary"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    fixture = (
        Path(__file__).resolve().parents[1]
        / "crates/pmetal-models/tests/fixtures/minimax_sparse.json"
    )
    config = json.loads(fixture.read_text())
    if args.tiled:
        config["text_config"]["max_position_embeddings"] = 512
    if args.release_blocks:
        text = config["text_config"]
        text.update(
            max_position_embeddings=4096,
            num_attention_heads=8,
            num_key_value_heads=4,
            head_dim=128,
            rotary_dim=64,
        )
        text["sparse_attention_config"].update(
            sparse_block_size=128,
            sparse_topk_blocks=16,
            sparse_num_index_heads=4,
            sparse_index_dim=128,
        )
    if args.expert_shard:
        args.mixed = True
        config["text_config"].update(
            hidden_size=6144,
            intermediate_size=3072,
            num_local_experts=1,
            num_experts_per_tok=1,
        )
    if args.mixed:
        config["text_config"]["shared_intermediate_size"] = 64
        config["quantization_config"] = {
            "quant_method": "mxfp8",
            "weight_block_size": [1, 32],
            "group_size": 16,
            "moe_quant_algo": "NVFP4",
            "moe_quant_format": "nvfp4-pack-quantized",
        }
    mx.random.seed(441)
    model = Model(ModelArgs.from_dict(config))
    weights = dict(tree_flatten(model.parameters()))
    for name, weight in weights.items():
        if "norm.weight" in name or name.endswith("correction_bias"):
            weights[name] = mx.random.uniform(-0.25, 0.25, weight.shape)
    model.load_weights(list(weights.items()))
    if args.quantize:
        params = {"group_size": 32, "bits": 4}
        nn.quantize(
            model,
            **params,
            class_predicate=lambda name, layer: (
                hasattr(layer, "to_quantized") and layer.weight.shape[-1] % 32 == 0
            ),
        )
        config["quantization"] = params
        weights = dict(tree_flatten(model.parameters()))
    if args.mixed:
        weights = mixed_weights(model, weights, args.expert_shard)
    model.eval()
    ids = [
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
        [7, 3, 4, 6, 2, 4, 8, 5, 7, 2, 4, 1, 6],
    ]
    if args.tiled or args.release_blocks:
        length = 2049 if args.release_blocks else 263
        for batch, row in enumerate(ids):
            row.extend((i * 17 + batch * 11) % 48 for i in range(len(row), length))
    logits = model(mx.array(ids))
    if args.mixed:
        save_mixed(args.output, weights)
    else:
        mx.save_safetensors(str(args.output / "model.safetensors"), weights)
    (args.output / "config.json").write_text(json.dumps(config, indent=2))
    (args.output / "reference.json").write_text(
        json.dumps(
            {
                "ids": ids,
                "logits": logits.flatten().tolist(),
            }
        )
    )


if __name__ == "__main__":
    main()
