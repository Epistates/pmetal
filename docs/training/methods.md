# Training Methods

Detailed guide to each training method: SFT, LoRA, DPO, SimPO, ORPO, KTO, GRPO, and more.

## Supervised Fine-Tuning (SFT)

Standard fine-tuning on instruction/response pairs. Used via `pmetal train`, or from Rust via
`pmetal_trainer::orchestrator::run_training()`.

### LoRA
Low-Rank Adaptation: trains small adapter matrices instead of full weights. Parameters:
- **rank** (`--lora-r`): Adapter rank (default: 16)
- **alpha** (`--lora-alpha`): Scaling factor (default: 32; the adapter output is scaled by alpha / rank)

### QLoRA
LoRA over a packed base: dense linear projections and stacked routed MoE expert projections
(`visit_experts_mut`) are packed into NF4, NVFP4, MXFP4, or 8-bit MLX affine gather-quantized
weights; adapters train in full precision, leaving only `lm_head`, MoE routers, and already-packed
FP8 weights as loaded.
```bash
pmetal train --model Qwen/Qwen3-0.6B --dataset train.jsonl --quantization nf4 --double-quant
```

### QAT (Quantization-Aware Training)
`--qat <scheme>` simulates quantization during the forward pass using a Straight-Through Estimator (STE) so LoRA, QLoRA, or `--full` weights adapt to the target export format (`int4`, `int4-sym`, `int8`, `nf4`, `nf4-dq`, `nvfp4`, `mxfp4`), with `--qat-delay <0..=0.95>` delaying activation until after initial warmup.
```bash
pmetal train --model Qwen/Qwen3-0.6B --dataset train.jsonl --qat mxfp4 --qat-delay 0.8
```

| `--quantization` | Storage | Bits/weight | Qwen3-0.6B loss (bf16: 2.604) |
|---|---|---|---|
| `nf4` | NF4 codes, absmax per `--quant-block-size` (64) | 4.25, 4.13 with `--double-quant` | 2.648 |
| `fp4` | NVFP4: E2M1, E4M3 scale per 16, FP32 scale per tensor | 4.5 | 2.660 |
| `mxfp4` | OCP MXFP4: E2M1, E8M0 scale per 32 | 4.25 | — |
| `int8` | 8-bit affine per `--quant-block-size` | 8.5 | 2.601 |

NF4 is the QLoRA paper's data type (Dettmers et al., 2023): its levels sit at a normal distribution's
quantiles, which is how pretrained weights are distributed. `fp4`, `mxfp4`, and `int8` run MLX's
fused quantized matmul; NF4 unpacks to the compute dtype first, since MLX has no NF4 kernel.
See [Training Overview](/training/overview/) for packed varlen SDPA and Level 1/2 compiled step ops.

### DoRA
Weight-Decomposed LoRA: decomposes weight updates into magnitude and direction for better training stability.
```bash
pmetal train --model Qwen/Qwen3-0.6B --dataset train.jsonl --dora
```

### Full-parameter fine-tuning
`--full` trains every weight of an existing checkpoint and saves a whole Hugging Face-layout model
(sharded safetensors with the checkpoint's config, tokenizer and chat template) that `infer` and
`serve` load, instead of an adapter. It runs through the same loop, optimizers, gradient
checkpointing and sequence packing as LoRA, on the inference path's own model.
```bash
pmetal train --model Qwen/Qwen3-0.6B --dataset train.jsonl --output ./tuned \
  --full --learning-rate 2e-5 --optimizer adamw_8bit --freeze-embeddings
```
It needs the weights, an f32 gradient per weight and the optimizer's state in memory, so it is
refused before loading when the estimate exceeds the device's recommended working set; 8-bit AdamW,
a frozen embedding and cut cross-entropy are what shrink it. The learning rate should be `1e-5` to
`5e-5` (the command refuses LoRA's `2e-4`). Pretraining from scratch is `pmetal pretrain`. See
[`pmetal train`](/cli/train/#full-parameter-fine-tuning).

## Preference Optimization

`pmetal preference` (alias `pmetal dpo`) trains a LoRA adapter on preference data with one of six
objectives, chosen with `--loss`. See [`pmetal preference`](/cli/preference/) for the data
formats and every flag.

```bash
pmetal preference --model Qwen/Qwen3-0.6B --dataset pairs.jsonl --loss dpo
```

The objectives that compare against a reference model (DPO, IPO, hinge, KTO) take it from the model
before training: a fresh LoRA adapter starts at zero, so each example is scored once up front and no
second copy of the model is held.

### DPO (Direct Preference Optimization)
Trains on preference pairs (chosen/rejected) without a reward model, pushing up the chosen
completion's log-probability ratio against the reference relative to the rejected one's
(arXiv:2305.18290). `--label-smoothing ε` turns it into Robust DPO (arXiv:2403.00409), an unbiased
loss for labels flipped a fraction ε of the time.

### IPO and hinge
IPO (arXiv:2310.12036) regresses the length-averaged margin to `1/(2β)` instead of pushing it
without bound. The hinge loss (SLiC, arXiv:2305.10425) stops pushing once the margin clears `1/β`.

### SimPO (Simple Preference Optimization)
Reference-free: the length-averaged log-probability is the reward, with a target margin set by
`--simpo-gamma-ratio` (γ/β) (arXiv:2405.14734).

### ORPO (Odds-Ratio Preference Optimization)
Combines SFT and preference optimization in a single stage: the chosen response's NLL plus an
odds-ratio penalty on the rejected one, with no reference model (arXiv:2403.07691).

### KTO (Kahneman-Tversky Optimization)
Preference optimization using prospect theory: works with binary feedback (good/bad) instead of
pairwise comparisons, measuring each completion against a KL reference point estimated from
mismatched completions in the batch (arXiv:2402.01306).

From Rust, `PreferenceTrainer` and `KtoTrainer` run the same loops:

```rust
use pmetal_core::TrainingConfig;
use pmetal_trainer::{KtoConfig, KtoTrainer, PreferenceLoss, PreferenceTrainer};

let mut trainer = PreferenceTrainer::new(
    PreferenceLoss::Dpo { beta: 0.1, label_smoothing: 0.0 },
    TrainingConfig::default(),
)?;
// trainer.train(&mut model, &pairs, &mut optimizer, |opt, lr| { /* set lr */ })?;

let mut kto = KtoTrainer::new(KtoConfig::default(), TrainingConfig::default())?;
// kto.train(&mut model, &samples, &mut optimizer, |opt, lr| { /* set lr */ })?;
```

## Reasoning Training

### GRPO (Group Relative Policy Optimization)
Samples multiple completions per prompt, scores them with reward functions, and optimizes policy relative to group performance.
```bash
pmetal grpo --model Qwen/Qwen3-0.6B --dataset reasoning.jsonl --reasoning-rewards
```

**Further GRPO options:**
- **VLM mode** (`--vlm`): Vision-Language Model support with image inputs
- **ML reward model** (`--reward-model`): Pretrained reward model scoring alongside heuristic rewards
- **Async reward pipelining** (`--async-rewards`): Background reward scoring concurrent with GPU training
- **Reward commands** (`--reward-cmd`, repeatable, with `--reward-weight`): a process you write, started once, that scores each batch over JSON lines; the batch carries the dataset's other columns, so it can score against the row
- **Verifiers** (`--reward-regex`, `--reward-json`, `--reward-json-schema`): a pattern the completion must match, a JSON document, a JSON document valid against a schema
- **Python reward functions** (`pmetal.grpo(..., reward_funcs=[fn], reward_weights=[...])`): callables `fn(prompts, completions, **columns) -> list[float]`

Rewards are weighted and summed with the built-in ones. One that cannot score a completion fails the run; it is never a silent `0`. See [`pmetal grpo`](/cli/grpo/#rewards).

`--num-iterations N` takes N optimizer updates on each batch of completions. The policy ratio is taken against the log-probs of the policy that generated them, so it is 1 on the first update and clipping (and GSPO) only act from the second.

### DAPO (Decoupled Clip and Dynamic sAmpling Policy Optimization)
`pmetal grpo --dapo`: token-level loss, no KL term, clip-higher (ε 0.2 below, 0.28 above), dynamic sampling of groups that are neither all right nor all wrong, and a penalty for completions cut off at the length limit (arXiv 2503.14476).

### Dr. GRPO and GSPO
`--loss-type dr_grpo` divides the summed token losses by a constant (completions × `--max-completion-length`) and stops dividing advantages by the group's standard deviation (arXiv 2503.20783). `--loss-type gspo` clips one ratio per completion, the length-normalized sequence likelihood ratio, in [1 − 3e-4, 1 + 4e-4] (arXiv 2507.18071); use it with `--num-iterations 2` or more.

### RLKD (Reinforcement Learning with Knowledge Distillation)
Combines GRPO policy gradient optimization with distillation from a frozen teacher model. Loss: `L = (1-alpha) * L_grpo + alpha * L_distill`.
```bash
pmetal rlkd --model Qwen/Qwen3-0.6B --teacher-model Qwen/Qwen3-4B --dataset reasoning.jsonl
```

## Embedding Training

Sentence-transformer fine-tuning for BERT/encoder models with contrastive learning objectives (`--loss info_nce|mnrl|triplet|cosent|cosine_similarity`). Supports pair and triplet datasets with configurable pooling (`--pooling auto|mean|cls|max|last_token|weighted_mean`) and L2 normalization (`--no-normalize` turns it off); `--lora` trains an adapter instead of the full model.
```bash
pmetal embed-train --model BAAI/bge-small-en-v1.5 --dataset pairs.jsonl --loss info_nce
```

## Pretraining

`pmetal tokenize` turns a text corpus (JSONL, Parquet, Arrow or a directory) into binary shards, and `pmetal pretrain --arch <architecture> --shards <shards>` trains a model from scratch on them, full-parameter with no LoRA. `--document-mask` keeps the documents of a packed row from attending to each other, and `--eval-shards` holds out a set for evaluation.

## MTP And Draft Training

`pmetal train-mtp` trains Gemma 4 assistant checkpoints and Qwen3Next/Qwen3.6 MTP predictor checkpoints for exact speculative decoding. Qwen checkpoints exported by this command can be loaded with `pmetal infer --mtp --mtp-model <dir>`.

`pmetal train-draft` trains DFlash block-diffusion draft checkpoints from tokenized shards and a frozen Qwen3 target for use with `pmetal dflash`.

## ANE Training
`pmetal train --ane` (experimental) trains on the Apple Neural Engine for supported models, with parts of the step on the CPU; if the ANE cannot take the model the run falls back to the GPU and says why.

## See Also

- [Training Overview](/training/overview/): Method availability matrix
- [Distillation](/training/distillation/): Knowledge distillation methods
