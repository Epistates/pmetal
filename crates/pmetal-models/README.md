# pmetal-models

Load model architectures from checkpoint configuration and dispatch inference through a shared Rust interface.

## Overview

The loader reads the architecture from the model configuration and selects an implementation at runtime. Check support for inference, fine-tuning, and quantized weights separately when selecting a checkpoint.

It sits between the runtime and the training and serving crates: it builds on
`pmetal-runtime`, `pmetal-native-models`, `pmetal-core`, `pmetal-data`,
`pmetal-gguf`, `pmetal-metal`, and `pmetal-cache` (with no dependency on
`pmetal-hub`). `pmetal-lora`, `pmetal-trainer`, `pmetal-serve`, `pmetal-ffi`
(with `native`), the `pmetal` CLI, and the Python bindings run models through it.
Compiled fast-path decode engines live in `pmetal-native-models` and are
re-exported at `pmetal_models::native`.

## Supported Architectures

`DynamicModel` detects **36 architectures** (**20** MoE-offloadable) from
`config.json` via exact `model_type` (or full `architectures` class name) lookup.
Any unlisted family fails with `UnsupportedModel` naming the `model_type` — never
guessed as a neighbor. See [`docs/models/supported.md`](../../docs/models/supported.md)
for the complete `model_type` matrix and reference-client parity notes.

| Family | `ModelArchitecture` | Notable variants / capabilities |
|--------|---------------------|--------------------------------|
| Llama | `Llama`, `Llama4`*, `Mllama` | Llama 2–3.3, Llama 4 Scout/Maverick (vision + MoE), Llama 3.2 Vision |
| Qwen | `Qwen2`, `Qwen3`, `Qwen3MoE`*, `Qwen3Next`*, `Qwen4Exp`* | Qwen 2/2.5/3 VL & Omni thinkers, Qwen 3.5/3.6/3.8 GDN + `fish_omni` + `minicpmo` (MiniCPM-o 5.5), Qwen4 PLE |
| DeepSeek / Kimi | `DeepSeek`*, `DeepSeekV4`*, `KimiLinear`* | V2/V3/R1/V3.2/GLM-5 DSA, Kimi K2/K2.5/VL, V4/V4.1 Flash (mHC, Engram), Kimi-Linear/K3 (KDA, BlockAttnRes, MoonViT) |
| Mistral | `Mistral`, `Mistral4`*, `Mixtral`* | Mistral 7B, Mistral 3/Ministral 3/Pixtral, Mistral 4 (MLA+DSA, Pixtral), Mixtral 8x7B/8x22B |
| Gemma | `Gemma`, `Gemma4`*, `DiffusionGemma` | Gemma 1–3 (lazy SigLIP vision), Gemma 4 dense/MoE (vision), DiffusionGemma |
| Phi / Cohere / Granite | `Phi`, `Phi4`, `Cohere`, `Granite`* | Phi 3/3.5/4, Command R/R+/A, Granite 3.x/4.0/4.0-H (Mamba-2) |
| Hybrid & MoE frontier | `NemotronH`*, `GptOss`*, `Olmoe`*, `Glm4Moe`*, `Inkling2`*, `MuseGlimmer`, `Nanbeige`, `Lfm2`, `Lfm2Moe`*, `Lfm3`, `MiniCpm5MoE`*, `Flint`*, `MiniMaxM3`*, `Step5`* | Hybrid Mamba/short-conv/lightning, vision (`Inkling2`, `MuseGlimmer`, `MiniMax-M3-VL`), looped depth (`Nanbeige`) |
| Encoders | `Bert` | BERT, RoBERTa, XLM-RoBERTa, CamemBERT, DistilBERT, ModernBERT |

`*` marks the **20** `MoeOffloadable` architectures supporting SSD/NVMe expert streaming.
*(Note: `step5_preview` is explicitly refused pending checkpoint-specific operators.)*

## Features

- **Dynamic Model Loading & Streaming ISQ**: auto-detect from `config.json`; safetensors, PyTorch (`pmetal-core::torch`), GGUF, MLX-quantized, NVIDIA ModelOpt (NVFP4/FP8), and layer-by-layer streaming in-situ quantization (`isq`: `Q4`/`Q6`/`Q8`/`Mxfp4`/`Nvfp4`/`DynamicQ4`/`DynamicQ8`/`Auto`)
- **Unified Generation, Speculation & Decision**: `generate`, `generate_cached`, pipelined streaming decode, `ThinkingBudget`, DFlash drafters, tree verification (`ddtree`), MTP heads, and quantized-backbone Clef decision models (`decision` with on-demand LM-head row dequantization)
- **Memory, Offload & TP Planning**: `load_policy`, `memory_budget`, `offload_plan` (`AdaptiveOffloadPlan`), `expert_prefetch` (`AsyncExpertPrefetcher`, `MarkovExpertPredictor`), direct GGUF expert streaming (`gguf_expert_stream`), transactional TP (`apply_sharding_plan`, `shard_for_tensor_parallel`), and `supports_varlen_packed_sdpa`
- **Vision & Omni Towers**: Llama 3.2 Vision, Gemma 3 (`siglip_vision`), Gemma 4, Llama 4 (`llama4_vision`), Pixtral (`pixtral_vision`, Mistral 3/4), MoonViT (`moonvit_vision`, Kimi K2.5/VL/K3), MiniMax-M3-VL, Muse Glimmer (`glimmer_vision`), Inkling 2, MiniCPM-o 5.5 (`minicpmo_vision`: NaViT 16× + Canvas 3-D M-RoPE), and Qwen2/2.5/3-VL & Omni unwrapping
- **Execution Backends**: `ModelThread`, optional Metal 4/MPP dispatch (`metal4_dispatch`), recurrent `looped_depth` (`Qwen4Exp`), `exlr8` v2/v4 trellis quantization, DiffusionGemma sampling, and Ollama Modelfile helpers

## Installation

```toml
[dependencies]
pmetal-models = "0.14"
```

## Usage

The following deterministic test isolates the generation loop from checkpoint loading. The logits function predicts the next token ID, which makes the output reproducible without downloading weights.

```rust
use pmetal_models::{GenerationConfig, generate};
use pmetal_runtime::compat::{Array, Exception};

fn main() -> Result<(), Exception> {
    const VOCAB: usize = 8;
    let counting = |input: &Array| -> Result<Array, Exception> {
        let seq = input.dim(1) as usize; // input is [1, seq]
        let mut logits = vec![0.0f32; seq * VOCAB];
        for t in 0..seq {
            logits[t * VOCAB + (t + 1) % VOCAB] = 10.0;
        }
        Ok(Array::from_f32_slice(&logits, &[1, seq as i32, VOCAB as i32]))
    };

    let output = generate(counting, &[0, 1], GenerationConfig::greedy(4))?;
    // The prompt, then the four generated ids.
    assert_eq!(output.token_ids, [0, 1, 2, 3, 4, 5]);
    Ok(())
}
```

With a real model, `DynamicModel::load` detects the architecture from `config.json`. It takes a
**local directory**; resolve HuggingFace ids with `pmetal_hub::download_model` first.

```rust,no_run
use pmetal_runtime::compat::Exception;
use pmetal_models::{DynamicModel, GenerationConfig, generate};

fn run(model_dir: &str, input_tokens: &[u32]) -> Result<Vec<u32>, Exception> {
    let mut model = DynamicModel::load(model_dir)?;

    let config = GenerationConfig::sampling(256, 0.7)
        .with_top_k(40)
        .with_top_p(0.95);

    // `token_ids` is the prompt followed by what was generated.
    let output = generate(|input| model.forward(input, None), input_tokens, config)?;
    Ok(output.token_ids)
}
```

## Loading Checkpoints

`DynamicModel::load` reads safetensors (single file or sharded), PyTorch pickles
(`pytorch_model.bin`, through the restricted reader in `pmetal_core::torch`) and GGUF, and
unpacks quantized checkpoints to dense tensors as it reads them: MLX affine and float modes
(mxfp4, nvfp4, mxfp8, per-module widths included), NVIDIA ModelOpt and block-scaled FP8.
For inference, `DynamicModel::load_with_options` with `keep_quantized` instead leaves an
MLX-quantized checkpoint's projections, embedding tables and stacked experts packed on their
layers, where MLX's quantized (gather) matmul reads them: a quarter of the memory and of the
bytes a decode step reads. Only three architectures (`Mllama`, `Bert`, `DiffusionGemma`)
cannot keep weights packed and unpack with a log message (`Qwen4Exp` stays packed).

A load must account for the whole model. It fails, naming the tensors and parameters, when a
checkpoint tensor reaches no parameter or when a parameter is never filled; the only
exceptions are named in `ModelArchitecture::load_policy` with the reason each is safe
(buffers the runtime computes itself, a tied head's spare copy, Cohere's bias-free
LayerNorm, Llama 4's parameter-free QK norm). A checkpoint quantized with a method pmetal
cannot read (GPTQ, AWQ, bitsandbytes and similar) is reported as that, not as noise.

## Sentence embeddings and cross-encoders

Use `pooling::SentenceTransformerPipeline::from_dir` for a checkpoint with `modules.json`
(load the transformer from `pipeline.config().transformer_path`, pass final hidden states and
pooling mask to `pipeline.forward`; `project` stops before L2 normalization). Use
`EncoderModel::classify` for sequence-classification cross-encoder logits.

## Architecture Detection

The `DynamicModel` automatically detects model architecture:

```rust,no_run
use pmetal_runtime::compat::Exception;
use pmetal_models::ModelArchitecture;

fn detect(model_dir: &str) -> Result<ModelArchitecture, Exception> {
    // Reads config.json: Llama, Qwen3, Mistral, Gemma, Phi, and so on.
    ModelArchitecture::detect(model_dir)
}
```

## Generation Configuration

`GenerationConfig::default()` samples; `greedy(n)`, `sampling(n, temperature)`, `creative(n)`,
`precise(n)` and the Qwen 3 presets start from other defaults, and
`GenerationConfig::from_model_dir` reads the model's own `generation_config.json`.

| Field | Description | Default |
|-------|-------------|---------|
| `max_new_tokens` | Maximum tokens to generate | 256 |
| `temperature` | Sampling temperature (0 = greedy) | 0.7 |
| `do_sample` | Enable stochastic sampling (false forces greedy) | true |
| `top_k` | Top-k sampling (0 = disabled) | 40 |
| `top_p` | Nucleus sampling threshold (1.0 = disabled) | 0.95 |
| `min_p` | Drop tokens below `min_p` times the top token's probability (0 = disabled) | 0.05 |
| `repetition_penalty` | Penalty for repeated tokens (1.0 = disabled) | 1.1 |
| `frequency_penalty`, `presence_penalty` | OpenAI-style penalties (0 = disabled) | 0.0 |
| `prefill_step_size` | Tokens processed per prefill chunk | 2048 |
| `logit_bias` | `(token, bias)` pairs added to the logits | none |
| `stop_tokens` | Tokens that stop generation | none |
| `seed` | Seed for reproducible draws | unseeded |

## Modules

| Module | Description |
|--------|-------------|
| `architectures/` | All 36 model implementations and vision towers |
| `common`, `decoder_layer`, `moe_routing`, `projection`, `cache_policy` | Shared transformer primitives, norms, `DecoderLayer`, MoE routing, projections, and KV layout policies |
| `dispatcher`, `resolve`, `loader`, `weight_format`, `fp8_utils`, `load_policy` | Dynamic model dispatch, checkpoint loading, GGUF mapping, FP8 unpacking, and load policies |
| `isq`, `exlr8`, `calibration`, `memory_budget`, `offload_plan` | Streaming ISQ, EXLR8 v2/v4 trellis quant, calibration, unified memory budget, and adaptive offload planning |
| `expert_layout`, `expert_io`, `expert_offload`, `expert_prefetch`, `expert_markov`, `gguf_expert_stream`, `pack_experts` | SSD/NVMe MoE expert packing, direct GGUF/safetensors streaming, async prefetch, and Markov prediction |
| `layer_stream`, `looped_depth`, `metal4_dispatch`, `model_thread` | SSD layer streaming, `Qwen4Exp` looped depth, optional Metal 4/MPP dispatch, and dedicated `ModelThread` |
| `generation`, `thinking_budget`, `rl_generation`, `pld`, `pld_index` | Generation loops, `ThinkingBudget`, batched RL sampling, and Prompt Lookup Decoding |
| `dflash_*`, `ddtree`, `gemma4_mtp`, `mtp`, `qwen3_next_mtp`, `speculative`, `speculator` | Speculative decoding: DFlash drafters, tree verification, MTP heads, and rejection sampling |
| `decision`, `pooling`, `ollama`, `traits` | Clef decision models (incl. quantized backbones), sentence embeddings, Modelfiles, and `CausalLMModel` / `ModelConfig` |
| `native` | Re-exports `pmetal-native-models` compiled fast-path engines (Qwen3, Gemma 4, DeepSeek, GPT-OSS, Llama 4) plus `pmetal-runtime` native helpers |

## Feature flags

| Feature | Default | Description |
|---------|---------|-------------|
| `ane` | yes | Apple Neural Engine inference (`generate_cached_ane_streaming`, ANE worker thread); enables `pmetal-metal/ane` and `pmetal-core/ane` |

## Requirements

- Rust 1.95 or later
- macOS 14 or later on Apple Silicon

## License

MIT OR Apache-2.0
