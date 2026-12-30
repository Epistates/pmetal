# Supported Models

Model-family support status for inference, embeddings, LoRA/QLoRA training, and direct architecture modules in PMetal.

PMetal supports a wide range of model architectures. Models are loaded from HuggingFace Hub or local safetensors with automatic architecture detection.

## Language Models

Loaded from the Hugging Face Hub or a local directory; the architecture is detected from `config.json`. `ARCHITECTURE_REGISTRY` registers **36** architectures (**20** MoE-offloadable, **17** vision-capable, **34** LoRA-trainable). All work with the CLI (`pmetal infer`), TUI, GUI, server, and SDK.

| Family | Architecture | Variants | `model_type` values |
|--------|-------------|----------|-------------------|
| Llama | `Llama` | 2, 3, 3.1, 3.2, 3.3 | `llama`, `llama3` |
| Llama 4 | `Llama4` | Scout, Maverick (vision; optional SSD/NVMe expert offloading) | `llama4`, `llama4_text` |
| Llama 3.2 Vision | `Mllama` | 11B, 90B (image input) | `mllama`, `mllama_text_model` |
| Qwen 2 / 2.5 / VL / Omni | `Qwen2` | 2, 2.5, Qwen2-VL, Qwen2.5-VL, Qwen2.5-Omni / Qwen2-Audio thinker (3D M-RoPE; image, video, and audio-thinker routing) | `qwen2`, `qwen2_5`, `qwen2_vl`, `qwen2_5_vl`, `qwen2_5_omni`, `qwen2_audio` (and their `_text` forms) |
| Qwen 3 / VL | `Qwen3` | dense, Qwen3-VL (3D M-RoPE + DeepStack; image and video input) | `qwen3`, `qwen3_vl` (and its `_text` form) |
| Qwen 3 MoE / VL-MoE / Omni | `Qwen3MoE` | e.g. Qwen3-30B-A3B, Qwen3-VL-MoE, Qwen3-Omni-MoE thinker (3D M-RoPE + DeepStack; full audio/talker pipeline in `pmetal-speech`; optional SSD/NVMe expert offloading) | `qwen3_moe`, `qwen3moe`, `qwen3_vl_moe`, `qwen3_omni_moe` (and its `_text` form) |
| Qwen 3.5 / 3.6 / 3.8 / MiniCPM-o 5.5 | `Qwen3Next` | hybrid Gated DeltaNet, dense and MoE; image, video, and audio (`fish_omni`, `fish_qwen3_omni`, `minicpmo` NaViT 16× vision + Canvas 3-D M-RoPE + Whisper audio/S3 TTS in `pmetal-speech`) input; optional SSD/NVMe expert offloading | `qwen3_next`, `qwen3next`, `qwen3_5`, `qwen3.5`, `qwen35`, `qwen3_5_text`, `qwen3_5_moe`, `qwen35moe`, `qwen3_5_moe_text`, `qwen3_6`, `qwen3.6`, `qwen3_6_text`, `qwen3_6_moe`, `qwen3_6_moe_text`, `fish_omni`, `fish_omni_text`, `fish_qwen3_omni`, `minicpmo` |
| Qwen 4 / Qwen 3.8 Flash Next | `Qwen4Exp` | sparse attention + hybrid Gated DeltaNet + PLE n-gram tables; image and video input; packed MLX / NVFP4 / GGUF; optional SSD/NVMe expert offloading | `qwen4_moe`, `qwen4_moe_text`, `qwen4_exp`, `qwen4_exp_text`, `qwen4exp`, `qwen4moe` |
| DeepSeek / GLM-5 DSA / Kimi K2 / K2.5 / VL | `DeepSeek` | V2, V3, R1, V3.2, GLM-5 DSA, Kimi K2/K2.5/VL (MLA, `DeepseekSparseIndexer` / `index_topk`, group-routed MoE, lazy MoonViT vision; optional SSD/NVMe expert offloading) | `deepseek_v2`, `deepseek_v3`, `deepseek_v32`, `deepseek2`, `glm_moe_dsa`, `kimi_k2`, `kimi_k25`, `kimi_vl` |
| DeepSeek V4 / V4.1 Flash | `DeepSeekV4` | mHC residual expansion, Engram n-gram memory, sparse MLA / shared-KV MQA, `sqrtsoftplus` / `hash_moe` routing; optional SSD/NVMe expert offloading | `deepseek_v4`, `deepseek_v41`, `deepseek_v41_text`, `memt_deepseek_v4` |
| Kimi Linear / K3 / K3.1 | `KimiLinear` | hybrid KDA + MLA + MoE, optional BlockAttnRes (`kimi_k3`/`kimi_k31`), lazy MoonViT vision; optional SSD/NVMe expert offloading | `kimi_linear`, `kimi_k3`, `kimi_k31` |
| Mistral / Mistral 3 / Ministral 3 / Pixtral | `Mistral` | 7B, Mistral 3, Ministral 3 (QK-norm / per-layer SWA), and Pixtral vision-language | `mistral`, `mistral3`, `ministral`, `ministral3`, `pixtral` |
| Mistral 4 / Mistral Large 4 | `Mistral4` | MLA + DSA sparse indexer (or GQA fallback), cross-layer KV/index sharing, MoE, lazy Pixtral vision; optional SSD/NVMe expert offloading | `mistral4`, `mistral_large4` |
| Mixtral | `Mixtral` | 8x7B, 8x22B sparse MoE; optional SSD/NVMe expert offloading | `mixtral` |
| OLMoE | `Olmoe` | AllenAI sparse MoE (`OLMoE-1B-7B`); optional SSD/NVMe expert offloading | `olmoe` |
| GLM-4.5 / 4.6 / 4.7 MoE | `Glm4Moe` | sparse MoE with shared experts; optional SSD/NVMe expert offloading | `glm4_moe`, `glm4moe`, `glm4_moe_lite`, `glm4moelite` |
| Gemma | `Gemma` | 1, 2, 3 (lazy SigLIP vision on Gemma 3 checkpoints) | `gemma`, `gemma2`, `gemma3`, `gemma3_text` |
| Gemma 4 | `Gemma4` | dense and MoE; image input on vision checkpoints; optional SSD/NVMe expert offloading | `gemma4`, `gemma4_text`, `gemma4_unified`, `gemma4_unified_text` |
| DiffusionGemma | `DiffusionGemma` | dense, MoE | `diffusion_gemma`, `diffusion_gemma_text` |
| Phi 3 | `Phi` | 3, 3.5 | `phi3` |
| Phi 4 | `Phi4` | 4 | `phi4` |
| Cohere | `Cohere` | Command R, R+, R7B, Command A | `cohere`, `cohere2`, `command_r`, `command-r` |
| Granite | `Granite` | 3.x (including MoE), 4.0, 4.0-H; optional SSD/NVMe expert offloading | `granite`, `granitemoe`, `granitemoeshared`, `granitemoehybrid` |
| Nemotron-H, Nemotron 3 | `NemotronH` | hybrid Mamba-2 and attention (Nemotron 3 Nano and Super, Nemotron-H 4B to 12B); optional SSD/NVMe expert offloading | `nemotron_h`, `nemotronh`, `nemotron-h` |
| GPT-OSS | `GptOss` | 20B, 120B; optional SSD/NVMe expert offloading | `gpt_oss`, `gptoss`, `gpt-oss` |
| Inkling 2 | `Inkling2` | 2-Mini, 2-Mini-Base; image input; optional SSD/NVMe expert offloading | `inkling2`, `inkling2_text`, `inkling2_loop`, `inkling2_loop_text` |
| Muse Glimmer | `MuseGlimmer` | 1.5 30B text, images and video frames with gated local and global attention. Requires the checkpoint template for chat. `--no-thinking` hides reasoning but still uses generation tokens. | `muse_glimmer`, `muse_glimmer_text` |
| Nanbeige | `Nanbeige` | looped decoder (`Nanbeige4.3-3B`) | `nanbeige` |
| LFM3 | `Lfm3` | hybrid short-conv + sliding/full attention (`LFM3-1.7B`) | `lfm3` |
| MiniCPM5 MoE | `MiniCpm5MoE` | gated-attention sparse MoE (`MiniCPM5-15B-A2.5B`, MLX & HF); optional SSD/NVMe expert offloading | `minicpm5_moe` |
| LFM2 / LFM2.5 | `Lfm2` | Dense short convolution and grouped-query attention. Verified packed 4-bit inference on LFM2.5-1.2B-Instruct. | `lfm2` |
| LFM2 MoE | `Lfm2Moe` | hybrid short-conv + GQA attention + sparse MoE (`LFM2.5-24B-A2B`); optional SSD/NVMe expert offloading | `lfm2_moe`, `lfm2moe`, `lfm2_5_moe` |
| Flint | `Flint` | sparse MoE + GQA (`Flint 40B-A2.5B`); optional SSD/NVMe expert offloading | `flint`, `flint_moe` |
| MiniMax M3 | `MiniMaxM3` | hybrid lightning/GQA or M3.1 Flash sparse text attention with MoE; lazy MiniMax-M3-VL vision; optional SSD/NVMe expert offloading | `minimax_m3`, `minimax_m3_text`, `minimax_m3_flash`, `minimax_m3_vl` |
| Step 5 | `Step5` | GQA + sparse MoE + optional sliding window (compatible text layouts only; `step5_preview` is refused); optional SSD/NVMe expert offloading | `step5`, `step5_text` |

MiniMax M3.1 Flash supports causal text with a standard full-history cache, plus lazy MiniMax-M3-VL vision attachment when `vision_config` and vision tensors are present. The loader accepts dense and MLX-converted weights and the release’s mixed MXFP8/NVFP4 format. Mixed weights stay packed. To stream NVFP4 routed experts directly, pass the same local model directory to `--model` and `--experts-dir` for inference or serving. External masks remain unsupported. Verification covers miniature checkpoints and one full-width released expert. Full-scale inference remains unverified.

> **Reference-client alignment note:** Architectures added for DeepSeek V4/V4.1 (`deepseek_v4`, `deepseek_v41`, `memt_deepseek_v4`), Kimi (`kimi_k2`, `kimi_k25`, `kimi_vl`, `kimi_linear`, `kimi_k3`, `kimi_k31`), Mistral 4 (`mistral4`, `mistral_large4`), MiniMax-M3-VL (`minimax_m3_vl`), and Qwen3-Omni (`qwen3_omni_moe`, `qwen2_5_omni`, `qwen2_audio`, `fish_qwen3_omni`) are implemented against published reference-client specifications and verified on miniature synthetic fixtures; checkpoints not locally downloaded have not yet been parity-checked against full released weights. Please report any checkpoint-specific key or config deltas via GitHub issues.

The released Step-5-Preview wrapper and its extracted text tower need per-layer rotary bases and head-wise attention gates. See the [configuration and generation checks](/audits/implementation/#model-coverage).

The Clef decision models (`pmetal decide`, `POST /v1/systemone`) run natively on Qwen3 and Qwen3.5 backbones (and Qwen4-MoE via `DynamicModel::forward_hidden_media`), and fall back to `DynamicModel::forward_hidden` for other architectures.

### SSD decoder layer streaming

For dense Llama, Mistral, Qwen2, Qwen3 and Muse Glimmer text decoders, `--resident-layers N` keeps the first N layers in memory. Each forward pass reads the remaining layers from the original safetensors checkpoint. The default omits streaming. Set N to zero to stream every layer, or choose a value below the decoder depth.

```sh
MODEL=/path/to/Qwen3-0.6B-4bit
pmetal infer --model "$MODEL" --resident-layers 14 --prompt "Explain gravity."
pmetal serve --model "$MODEL" --resident-layers 14
```

To select the split automatically, use `--auto-layers` instead of `--resident-layers`. Add `--target-ram-gb` to set a smaller budget than the Metal device’s recommended working set.

```sh
pmetal infer --model "$MODEL" --auto-layers --prompt "Explain gravity."
pmetal serve --model "$MODEL" --auto-layers --target-ram-gb 12 --max-seq-len 4096
```

The planner reserves 20% headroom and estimates the dense KV cache at four bytes per scalar for the requested context. It accounts for alignment in both prefetch buffers. It keeps the largest prefix that fits, including all layers when possible. If no split fits, reduce the context or the number of active sequences, or increase the budget. The budget guides placement and does not enforce an operating-system memory limit.

For serving, each continuous-batching slot gets a cache allowance. In automatic mode the RAM prefix cache defaults to disabled. Set `--prefix-cache-mb` to reserve a bounded cache before planning. Specifying only a positive `--prefix-cache-entries` reserves 2 GiB.

Budget memory for embeddings, the final norm and output head, the KV cache, activations, resident layers and two aligned layer buffers. The reader prefetches one layer ahead. Streaming trades extra disk reads per token for lower weight residency. No repacking is required.

For Muse Glimmer, text inference reads the language tower from the original multimodal checkpoint. It preserves the sliding and global attention schedule and supports the `language_model.model.layers.N` and `model.language_model.layers.N` namespaces. Images and video frames can use the same streamed decoder.

The loader accepts standard `model.layers.N` or `layers.N` names with floating-point weights or compatible MLX packed projections. Inference uses the shared GPU decoder and serial layer execution. Use a fused checkpoint for adapted weights. Runtime adapters, FP8 conversion, in-situ quantization, ANE, draft models and MTP are unavailable in this mode. Glimmer images and video frames are the only supported media inputs with dense streaming.

Rust callers can use `DynamicModel::load_with_layer_budget(path, bytes, context, sequences)` to obtain the model and the selected plan, or `DynamicModel::load_layer_streamed(path, n)` for explicit placement and inspect `layer_stream_stats()`. Streamed layers contain placeholders between forwards. Use a fully loaded model for training, editing or export.

### Muse Glimmer images and video

Use the original multimodal directory with its tokenizer and chat template. Pass one `--image` flag per file in prompt order.

```sh
pmetal infer --model "$GLIMMER" --image photo.png --prompt "What does the sign say?" --auto-layers --target-ram-gb 12
```

The Glimmer 1.5 processor uses RGB, Lanczos resizing and a cap of 4,096 merged tokens per image. Each group of four 14×14 patches produces one image token. Budget context for the images, chat template, reasoning and answer. For video, pass a directory of extracted frames in natural filename order and specify the rate of those frames. PMetal does not decode video containers.

```sh
pmetal infer --model "$GLIMMER" --video frames --video-fps 30 --prompt "What changes in this clip?" --auto-layers
```

The capability report reads placeholder IDs from `config.json`. Video requires a distinct unsigned 32-bit `video_token_id` and compatible `video_processor` settings in `processor_config.json`. Still images work without those video settings. The CLI checks the expanded prompt plus requested output against the checkpoint context. HTTP caps output at the remaining space in the smaller of the server and model contexts.

The released processor samples uniformly at a target of two frames per second, up to 600 frames. It assumes 24 fps if the source rate is missing. Each pair uses the first frame’s timestamp and up to 256 merged tokens. A single frame is repeated. The encoder processes up to 4,096 merged tokens per batch. All pairs still count toward the context limit, so shorten the clip or increase the context for long inputs.

With `--auto-layers`, the CLI inspects image dimensions and estimates memory for the vision weights, temporary arrays for the largest encoder batch and the projected rows for all media. It streams the vision blocks from the original shards if the resident encoder would exceed the budget. It releases the encoder before loading the decoder and accounts for the retained media features and prompt embeddings. Text-only CLI prompts skip the vision reservation.

The server [checks source frames](/cli/serve/) before sampling and decodes only the selected frames. When resizing reduces the pixel count, it downsizes each decoded frame on the CPU before queueing it for the model. The CLI keeps paths until the corresponding batch is needed. Both paths look up text embeddings only for the non-media positions of mixed prompts.

The server can receive images and video after the decoder is loaded. Automatic placement reserves space for the encoder and a serial media request up to the configured context, with at most 4,096 merged tokens per encoder batch. The planner chooses the split that keeps the most decoder layers resident. When two splits keep the same number, it prefers resident vision blocks to avoid extra reads. The server loads the encoder lazily on the first media request. A streamed encoder keeps its patch embedder, adapter and output projection resident and reads each vision block once per encoder batch using two page-aligned buffers. The estimate includes promoted BF16 matrices. Actual memory also depends on allocator behavior, image decoding and attention kernels.

Rust callers can use `GlimmerVision::load_with_budget(path, bytes, counts)` for a sequence of batch token counts from `GlimmerMedia::batch_counts` or `GlimmerVision::load_streamed(path)` to force streaming. Inspect `stream_stats()` for block reads. Set `AutoResidencyOptions::reserve_glimmer_vision` for a shared decoder and load its encoder with `GlimmerVision::load_for_decoder`.

### SSD expert streaming

For automatic placement on a compatible MoE checkpoint, use the original local model directory.

```sh
MODEL=/path/to/Qwen4-35B-A3B-MLX-4bit
pmetal infer --model "$MODEL" --auto-layers --target-ram-gb 8 --prompt "Explain sparse routing."
pmetal serve --model "$MODEL" --auto-layers --target-ram-gb 8 --max-seq-len 4096
```

PMetal reads tensor headers and estimates the cost of resident weights and KV state for each active sequence. It leaves 20% headroom. When space is tight it first tries streaming per-layer embedding tables, respecting `--ple-offload`. If the experts still exceed the budget it streams routed experts and divides the remaining space between read buffers and a cache of whole expert records. This preserves the model’s routing decisions. Use `--expert-cache-mb` to cap that cache or set it to zero to disable caching.

Automatic placement skips the SSD speed probe, so speculative expert prefetch stays off unless requested with `--expert-prefetch on`. The planner reserves space for two additional routes when prefetch is enabled.

The same serving slot and RAM prefix cache rules apply as for dense placement. A budget too small for the base weights, KV state and minimum read buffers fails before weight loading. Actual memory use can vary with activations, allocator behavior and file-backed pages. Rust callers can use `DynamicModel::load_auto_resident(path, bytes, context, sequences, options)` for either placement strategy.

To force expert streaming, point both `--model` and `--experts-dir` at the original local directory. This works with `infer` and `serve` and requires no second copy of the weights.

```sh
MODEL=/path/to/Qwen4-35B-A3B-MLX-4bit
pmetal infer --model "$MODEL" --experts-dir "$MODEL" --prompt "Explain sparse routing."
```

PMetal reads routed experts from `model.safetensors` or the shards named in `model.safetensors.index.json`. Attention, routers and shared experts still need resident memory. This option does not stream whole decoder layers on dense models.

- Dense expert weights can use F16, BF16 or F32 in supported split, stacked or fused layouts.
- Split or stacked MLX projections can use affine 2/4/8-bit, MXFP4, MXFP8 or NVFP4 with compatible groups and sidecars. The general reader requires a uniform expert encoding. MiniMax M3.1 Flash has a dedicated mixed MXFP8/NVFP4 reader.
- Packed fused projections, missing sidecars and unsupported layouts fail at attachment. For checkpoints supported by [pack-experts](/cli/pack-experts/), you can also supply a separate packed directory.

See the [checkpoint and fixture checks](/audits/implementation/#direct-ssd-expert-streaming) for the extent of verification.

### Not supported yet

A `model_type` maps to exactly one architecture above or to none, so a family that is not listed is refused by name, with an error that names the `model_type`, says it is not supported yet and lists the supported families. It is never run as the nearest family it resembles. The checkpoints that look closest to a supported family, and are declined:

| Family | `model_type` values | Why |
|--------|--------------------|-----|
| Qwen2-MoE | `qwen2_moe` | the shared-expert layout differs from Qwen3-MoE |
| LLaVA, LightOnOCR | `llava`, `llava_next`, `llava_next_video`, `llava_onevision` | a vision wrapper around the decoder (`mistral3`, `ministral3`, `mistral4`, `mistral_large4`, and `pixtral` are supported) |
| Mistral Multimodal Embed | `mistral_contrastive` | multimodal contrastive embedding models are not implemented |
| DeepSeek V1, DeepSeek-VL | `deepseek`, `deepseek_vl`, `deepseek_vl_v2`, `deepseek_vl_hybrid`, `deepseek_ocr`, `deepseek_ocr2` | plain attention or unsupported vision wrappers (`deepseek_v2`, `deepseek_v3`, `deepseek_v32`, `glm_moe_dsa`, `deepseek_v4`, `deepseek_v41`, and `memt_deepseek_v4` are supported) |
| GLM | `glm4`, `glm5_next` | not implemented (`glm4_moe`, `glm4_moe_lite`, and `glm_moe_dsa` are supported) |
| Voxtral | `voxtral`, `voxtral_realtime` | speech/audio model, not a causal text decoder |
| MiniMax | `minimax`, `minimax_m2`, `minimax_m25`, `minimax_text_01` | not implemented (`minimax_m3`, `minimax_m3_flash`, and `minimax_m3_vl` are supported) |
| Gemma 3n, Gemma 4 assistant, PaliGemma, embedding Gemma | `gemma3n`, `gemma4_assistant`, `gemma4_unified_assistant`, `paligemma`, `embedding_gemma2` | different architectures or speculative drafters (`--draft-model`) |
| Phi-1, Phi-2, Phi-3.5-MoE, Phi multimodal | `phi`, `phimoe`, `phi3small`, `phi3_v`, `phi4mm`, `phi4_multimodal` | different architectures |
| Granite variants | `granite_swa`, `granitemoe_swa`, `granite_switch`, `granite_speech`, `granite4_vision`, `granite_vision`, `granite_docling`, `granite_docling_text` | sliding-window, speech and vision variants |
| Nemotron-H Omni and Puzzle, Nemotron | `nemotron_h_omni`, `nemotron_h_puzzle`, `nemotron` | different architectures |
| LFM2 VL, LFM3 multimodal, Ling / Ring (Bailing), Molmo 3, Amazon Ergo | `lfm2_vl`, `lfm3_vl`, `lfm3_omni`, `lfm3_audio`, `bailing_moe*`, `bailing_hybrid`, `molmo3`, `ergo` | not implemented (`lfm2_moe` and `lfm3` text checkpoints are supported) |
| Step-5-Preview | `step5_preview` | requires head-wise attention gates, per-layer RoPE bases/fractions, sparse attention, router bias, and clipped SwiGLU |

The same is true of the rest of the Hub's trending families (MiMo, Hunyuan, OLMo, SmolLM3, EXAONE, Apertus, Falcon, ERNIE 4.5, Mamba/Jamba and others): a `model_type` outside the tables above is refused, not guessed.

Quantized checkpoints load packed: MLX-quantized checkpoints (affine, mxfp4, nvfp4, mxfp8), NVIDIA ModelOpt NVFP4 and FP8, and gpt-oss MXFP4. ANE whole-model inference supports int8 and 6D LUT4/LUT6 palettized weights.

Gemma 4 MTP assistant checkpoints (`model_type = "gemma4_assistant"` and
`gemma4_unified_assistant`) are supported as draft assistants via
`pmetal infer --draft-model <assistant>`. Greedy and sampling
generation both use exact speculative verification, and the standard sampling controls
(`--temperature`, `--top-k`, `--top-p`, `--min-p`, the penalties) carry through it.

Qwen3Next/Qwen3.6 checkpoints with bundled `mtp.*` weights can enable exact
speculative decoding with `pmetal infer --mtp --mtp-draft-tokens 3`. Bundled MTP
supports multiple predictor layers, FP8 target/MTP weights, packed expert offload, and
LoRA-merged Qwen3Next targets. LoRA and packed expert offload are separate modes; fuse the
adapter first if you need both. MTP inference reports draft acceptance, average accepted
draft tokens per verify step, and target bonus/correction token counts.

Both MTP heads draft the tokens after the target's own next token: the head reads the
target hidden state that predicted that token beside the token's embedding, as the heads
are trained to. One target forward then checks the drafts and emits the accepted ones plus
one token of the target's, so greedy output is the target's own greedy decode.

Custom MTP and draft checkpoint creation is available from the CLI. Use `pmetal train-mtp`
to export Gemma 4 assistant checkpoints or Qwen `mtp.*` predictor checkpoints, then load
Qwen predictors with `pmetal infer --mtp --mtp-model ./qwen-mtp`. Use `pmetal train-draft`
to export DFlash draft checkpoints for the dedicated `pmetal dflash` runtime.

## Embedding / Encoder Models

| Family | Architecture | Variants | `model_type` values |
|--------|-------------|----------|-------------------|
| BERT | `Bert` | BERT, RoBERTa, XLM-RoBERTa, CamemBERT, DistilBERT, ModernBERT | `bert`, `roberta`, `xlm-roberta`, `xlm_roberta`, `camembert`, `distilbert`, `modernbert` |

## LoRA / QLoRA Training Support

Training coverage varies by architecture: `Lfm2` and `MuseGlimmer` are inference-only (`supports_lora: false`). QLoRA (`--quantization nf4|fp4|mxfp4|int8` on the CLI and in `pmetal-lora` / `pmetal-trainer`) packs dense projections and stacked routed MoE expert projections (`visit_experts_mut`) into MLX affine gather-quantized weights (4-bit for `nf4`/`fp4`/`mxfp4`, 8-bit for `int8`), leaving only `lm_head`, MoE routers, and already-packed/FP8 weights as loaded. LoRA adapts routed experts of `visit_experts_mut` MoE families at rank `r / top_k` and writes PEFT directories (`adapter_model.safetensors` and `adapter_config.json`).

| Model kind | Command |
|------------|---------|
| Decoder language models | `pmetal train` (and `preference`, `grpo`, `rlkd`, `distill`) |
| DiffusionGemma | `pmetal train-diffusion` (`--quantization nf4\|fp4\|mxfp4\|int8` for QLoRA) |
| BERT-family encoders | `pmetal embed-train` (`--lora`) |

## GGUF Checkpoints

A `.gguf` file (or a directory whose weights are GGUF) loads for `pmetal infer`, `pmetal eval` and `pmetal serve` with its configuration and tokenizer read from the file. Under default inference (`keep_quantized`), compatible GGUF tensors repack into MLX quantized projections (`gguf_to_mlx_quant_params`); `--isq` applies streaming in-situ quantization during load. The architectures that load from GGUF are the dense decoders Llama, Qwen 2, Qwen 3, Mistral, Gemma 1 to 4 and Phi 3 / Phi 4, as well as MoE/MLA/GDN models (`Qwen3-MoE`, `Mixtral`, `OLMoE`, `GLM-4 MoE`, `DeepSeek`, `Qwen3Next`/`Qwen 3.5`, and `Qwen4Exp`); load any other family from its safetensors weights. That includes the files `pmetal quantize` writes (see [Quantization](/models/quantization/)).

For Gemma the file's conventions are undone on load: the norm weights of Gemma 1 to 3, which a GGUF stores with the 1 that their norm adds already applied, the tensor names of the four-norm block (Gemma 2 to 4), the sliding window, the local and global rope bases and the soft caps. A Gemma 4 file also states which layers slide, the key/value heads of each layer, the two head widths and the share of a full-attention head that rotates (the `rope_freqs` tensor); a full-attention layer with no `attn_v` takes its values from its keys. The dense Gemma 4 text models load; the E2B and E4B models (per-layer input embeddings), the mixture-of-experts models and a head of the file's own are refused by name.

## See Also

- [Speech Models](/models/speech/): Qwen3-TTS, Qwen3-ASR, Cohere Transcribe 2.0, Fish Audio Realtime1-Mini-Thinker (`fish_omni`), and MiniCPM-o 5.5 (`minicpmo`), and their parity with the reference
- [Model Merging](/models/merging/): Merge strategies
- [Quantization](/models/quantization/): GGUF quantization
