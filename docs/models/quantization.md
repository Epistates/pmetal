# Quantization

GGUF and MLX quantization, importance matrices and KL-calibrated per-tensor types.

`pmetal quantize` writes a GGUF file (or an MLX-format directory) from a safetensors model, optionally fusing a LoRA adapter first (GGUF only). The method is chosen with `--method`.

## GGUF Methods

33 methods:

| Group | `--method` values |
|-------|-------------------|
| Adaptive | `dynamic` (default): mixed precision, with the type of each tensor chosen per layer (guided by an importance matrix when given) |
| K-quants | `q2_k`, `q3_k_s`, `q3_k_m`, `q3_k_l`, `q4_k_s`, `q4_k_m`, `q5_k_s`, `q5_k_m`, `q6_k` |
| Non-linear IQ1–IQ4 | `iq1_s`, `iq1_m`, `iq2_xxs`, `iq2_xs`, `iq2_s`, `iq3_xxs`, `iq3_s`, `iq4_nl` (~4.5 bpw), `iq4_xs` (~4.25 bpw) |
| Legacy | `q4_0`, `q4_1`, `q5_0`, `q5_1`, `q8_0`, `q8_1` |
| Low-bit | `q1_0`, `tq1_0`, `tq2_0` |
| Block floating point | `mxfp4`, `nvfp4` |
| Unquantized | `bf16`, `f16`, `f32` |

```bash
pmetal quantize --model ./output --output model.gguf --method q4_k_m
```

The size suffixes follow GGUF naming: `s` small, `m` medium (the usual choice), `l` large. `pmetal quantize --help` lists every value.

A K-quant method names a mix, not one type. `q3_k_m` stores most tensors in Q3_K and keeps the ones that matter most at more bits: `attn_v` in Q5_K for the first two layers and Q4_K after, `ffn_down` in Q5_K for the first sixteenth of the layers and Q4_K after, `attn_output` in Q4_K, and the output head in Q6_K. `q4_k_m` and `q5_k_m` raise `attn_v` and `ffn_down` to Q6_K in the first and last eighth of the layers and every third layer between. The mix is the reference quantizer's for every method, layer by layer, including the special cases for 80-layer grouped-query models and eight-expert models, so a file is the same size and quality as the one that quantizer writes under the same name. A model whose head is tied to its embedding has no `output.weight`, and the embedding is then stored as a head, in Q6_K.

`iq1_*` through `iq4_*` store indices into non-linear lookup/grid tables (`pmetal-gguf::iq_encode`
with recipe sensitive-tensor promotion), reconstructing tensors more closely than linear formats
at comparable bit budgets; they benefit most from an importance matrix (`--imatrix` or `--calibration-dataset`).

## Importance Matrix

An importance matrix records, for each weight matrix, how large the activations in each input channel are on representative text. The quantization error of a weight matters in proportion to the activations it meets, so the quantizers (legacy and K-quants and the non-linear 4-bit formats) choose their scales to minimise the error weighted by it, and under `dynamic` it also steers which tensors get more bits.

`pmetal imatrix` measures one, as a GGUF imatrix file (or the legacy `.dat` format for a `.dat` path), by running the model over calibration data in chunks of `--ctx-size` tokens:

```bash
pmetal imatrix --model ./output --dataset calibration.txt --output imatrix.gguf
pmetal quantize --model ./output --output model.gguf --method q4_k_m --imatrix imatrix.gguf
```

The calibration data is a text file (one document), or a JSONL or Parquet dataset (local or a Hub id), rendered as for training: conversations through the model's chat template. Use a few hundred chunks of text like what the model will run on. For a one-off quantization, `--calibration-dataset` does the same measurement in the same run, on the model being quantized (with `--calibration-ctx-size` defaulting to `512` and `--calibration-chunks` defaulting to `0` for all chunks):

```bash
pmetal quantize --model ./output --output model.gguf --method iq4_xs --calibration-dataset calibration.txt
```

When `--method dynamic` is active without `--kl-calibrate`, `--importance-percentile` (default `0.2`), `--attention-high-precision`, and `--edge-layers-high-precision` tune which tensors are promoted to higher precision.

A measured matrix is reusable: it depends on the model and the data, not on the quantization method, so one file serves every quantization of that model. `--imatrix` also reads the files other tools write, in either format. Mixture-of-experts layers are measured per expert, counting only the tokens routed to each. A weight matrix the measurement could not reach is reported and quantized without importance.

## KL-Calibrated Quantization

`--kl-calibrate` chooses each tensor's quantization type by measuring reconstruction damage (NRMSE and cosine distance) under `--target-bpw` and `--kl-threshold` (default `0.01`). Add `--kl-validate` for post-quantization logit-space KL divergence and top-1 flip rate, and `--ple-precision auto|bf16|f16|q8|q6|q5|q4` to control Per-Layer Embedding / n-gram table precision independently.

```bash
pmetal quantize --model ./output --output model.gguf --kl-calibrate --target-bpw 4.5
```

## MLX Format

`--format mlx` writes an MLX-layout quantized checkpoint (`model.safetensors`, `config.json` with both `quantization` and `quantization_config`, and the tokenizer files) into the `--output` directory, at `--bits` (3, 4, 5, 6 or 8; default 4) and `--group-size` (default 64); `--target-bpw` sets a per-tensor bit allocation budget. It takes no `--lora`: fuse the adapter first with `pmetal fuse`.

```bash
pmetal quantize --model ./output --output ./model-mlx --format mlx --bits 4
```

## GGUF as Input

`pmetal infer`, `pmetal eval` and `pmetal serve` load a GGUF file directly, including one written by `pmetal quantize`, for the architectures listed under [GGUF Checkpoints](/models/supported/#gguf-checkpoints). Under default inference (`keep_quantized`), compatible GGUF tensors repack into MLX quantized projections (`gguf_to_mlx_quant_params`); `--isq` applies streaming in-situ quantization during load.

## Streaming In-Situ Quantization (ISQ)

Pass `--isq off|q4|q6|q8|mxfp4|nvfp4|dynamic-q4|dynamic-q8|auto` to `pmetal infer` or `pmetal serve` to quantize dense safetensors and GGUF checkpoints layer by layer during load (`StreamingIsqQuantizer`), avoiding a full-model dense memory peak while preserving `lm_head`, embeddings, norms, routers, and boundary `o_proj`/`down_proj` layers.

## Quantized Checkpoints as Input

PMetal also loads already-quantized checkpoints packed, without dequantizing them: MLX-quantized (affine, mxfp4, nvfp4, mxfp8), NVIDIA ModelOpt NVFP4 and FP8, and gpt-oss MXFP4. QLoRA (`pmetal train --quantization nf4|fp4|mxfp4|int8`) packs the base of the model it trains.

## FP8 Runtime Quantization

For inference-time memory reduction without GGUF conversion:

```bash
pmetal infer --model Qwen/Qwen3-4B --fp8 --chat
```

Converts to FP8 (E4M3) at load time for approximately 2x memory reduction.

## KV Cache Quantization

Separately from weights, `pmetal infer` and `pmetal serve` compress the KV cache:

- Affine quantization: `--kv-quant 2|3|4|5|6|8` (`pmetal infer` rejects `0` — use `--no-kv-quant` to keep FP16; `pmetal serve` accepts `0` or `--no-kv-quant`), with `--kv-group-size`, asymmetric `--kv-k-bits` / `--kv-v-bits`, `--kv-qjl`, and `--kv-quant-preset q2_5|q3_5`.
- TurboQuant: `--kv-turboquant` (rotated, bit-packed keys and values, plus `q2_5|q3_5` mixed-precision presets). Both Affine and TurboQuant now run natively inside `FusedBatchKVCache` for continuous batching in `pmetal serve`, scaling admission budgets by compressed bytes per token.

## See Also

- [pmetal quantize](/cli/quantize/): CLI reference
- [pmetal imatrix](/cli/imatrix/): Measure an importance matrix
- [Supported Models](/models/supported/): Compatible architectures
