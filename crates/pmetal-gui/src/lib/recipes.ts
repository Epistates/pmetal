import { isTauriRuntime, listJobRecipes, type FormInfo, type JobKey, type JobRecipe, type ModelProfile } from './api.js';
import { defaultsOf, evaluateVisibleWhen } from './forms.js';
import type { JobFields } from './specs.generated.js';

export interface TrainingRecipe<K extends JobKey = JobKey> {
  id: string;
  label: string;
  badge?: string;
  summary: string;
  tags?: string[];
  visible_when?: string | null;
  values: Partial<Record<JobFields[K], string>>;
}

const TRAIN_RECIPES: readonly TrainingRecipe<'train'>[] = [
  {
    id: 'auto-fit-lora',
    label: 'Auto-Fit Fast LoRA',
    badge: 'Recommended',
    summary: 'Automatic batch/sequence sizing with Cut Cross-Entropy and sequence packing.',
    values: {
      auto_fit: 'true',
      cut_cross_entropy: 'true',
      lora_r: '16',
      lora_alpha: '32',
      quantization: 'none',
      optimizer: 'adamw',
      learning_rate: '0.0002',
      epochs: '3',
      no_sequence_packing: 'false',
      full_finetune: 'false',
    },
  },
  {
    id: 'low-vram-qlora',
    label: 'Low-Memory 4-bit QLoRA',
    badge: '70% less VRAM',
    summary: 'NF4 double-quantization with 8-bit AdamW, Cut Cross-Entropy, and checkpointing.',
    values: {
      quantization: 'nf4',
      double_quant: 'true',
      cut_cross_entropy: 'true',
      no_gradient_checkpointing: 'false',
      optimizer: 'adamw_8bit',
      lora_r: '16',
      lora_alpha: '32',
      batch_size: '1',
      gradient_accumulation_steps: '4',
      full_finetune: 'false',
    },
  },
  {
    id: 'dora-loraplus',
    label: 'DoRA + LoRA+ Precision',
    badge: 'Quality',
    summary: 'Weight-decomposed DoRA with rsLoRA scaling and 16x LoRA+ B-matrix learning rate.',
    values: {
      dora: 'true',
      rslora: 'true',
      loraplus_lr_ratio: '16',
      cut_cross_entropy: 'true',
      quantization: 'none',
      lora_r: '32',
      lora_alpha: '64',
      optimizer: 'adamw',
      full_finetune: 'false',
    },
  },
  {
    id: 'layer-streamed-lora',
    label: 'Layer-Streamed LoRA',
    badge: 'Low RAM',
    summary: 'Streams frozen decoder layers from safetensors with Cut Cross-Entropy and 8-bit AdamW.',
    tags: ['lora', 'streaming', 'low-memory'],
    values: {
      stream_layers: 'true',
      cut_cross_entropy: 'true',
      no_gradient_checkpointing: 'false',
      quantization: 'none',
      optimizer: 'adamw_8bit',
      lora_r: '16',
      lora_alpha: '32',
      batch_size: '1',
      gradient_accumulation_steps: '4',
      full_finetune: 'false',
    },
  },
  {
    id: 'full-finetune',
    label: 'Full Fine-Tune',
    badge: 'Max Capacity',
    summary: 'Updates all weights directly with Cut Cross-Entropy and gradient checkpointing.',
    visible_when: 'model.full_finetune',
    values: {
      full_finetune: 'true',
      cut_cross_entropy: 'true',
      no_gradient_checkpointing: 'false',
      optimizer: 'adamw',
      learning_rate: '0.00002',
      batch_size: '1',
      gradient_accumulation_steps: '8',
    },
  },
];

const GRPO_RECIPES: readonly TrainingRecipe<'grpo'>[] = [
  {
    id: 'reasoning-grpo',
    label: 'Reasoning GRPO',
    badge: 'Recommended',
    summary: 'Group Relative Policy Optimization with built-in reasoning and format rewards.',
    values: {
      loss_type: 'grpo',
      dapo: 'false',
      reasoning_rewards: 'true',
      num_generations: '8',
      beta: '0.04',
      lora_r: '16',
      lora_alpha: '32',
      max_seq_len: '2048',
      max_completion_length: '1024',
    },
  },
  {
    id: 'dapo-clip-higher',
    label: 'DAPO Clip-Higher',
    badge: 'Long-CoT',
    summary: 'Decoupled clip bounds and dynamic sampling for long chain-of-thought RL.',
    values: {
      loss_type: 'dapo',
      dapo: 'true',
      reasoning_rewards: 'true',
      num_generations: '8',
      beta: '0.0',
      lora_r: '16',
      lora_alpha: '32',
      max_seq_len: '4096',
      max_completion_length: '2048',
    },
  },
];

const PREFERENCE_RECIPES: readonly TrainingRecipe<'preference'>[] = [
  {
    id: 'dpo-balanced',
    label: 'DPO Balanced',
    badge: 'Recommended',
    summary: 'Direct Preference Optimization with LoRA and cosine learning rate schedule.',
    values: {
      loss: 'dpo',
      beta: '0.1',
      lora_r: '16',
      lora_alpha: '32',
      learning_rate: '0.00005',
      full_finetune: 'false',
    },
  },
  {
    id: 'simpo-ref-free',
    label: 'SimPO Reference-Free',
    badge: 'Memory-Lean',
    summary: 'Reference-free margin optimization with lower memory footprint than DPO.',
    values: {
      loss: 'simpo',
      beta: '2.0',
      simpo_gamma_ratio: '0.5',
      lora_r: '16',
      lora_alpha: '32',
      learning_rate: '0.00005',
      full_finetune: 'false',
    },
  },
  {
    id: 'orpo-single-stage',
    label: 'ORPO Single-Stage',
    badge: '1-Stage',
    summary: 'Combines SFT and odds-ratio preference alignment in one training run.',
    values: {
      loss: 'orpo',
      beta: '0.1',
      lora_r: '16',
      lora_alpha: '32',
      learning_rate: '0.00008',
      full_finetune: 'false',
    },
  },
];

const SERVE_RECIPES: readonly TrainingRecipe<'serve'>[] = [
  {
    id: 'production-prefix-cached',
    label: 'Production Prefix-Cached',
    badge: 'Recommended',
    summary: 'Bounded GPU prefix cache tuned for repeated system prompts and multi-turn chat.',
    tags: ['serve', 'prefix-cache', 'production'],
    values: {
      continuous_batch: 'false',
      prefix_cache_entries: '256',
      prefix_cache_mb: '4096',
      max_concurrent: '16',
      request_timeout: '1800',
    },
  },
  {
    id: 'continuous-batching',
    label: 'Continuous Batching',
    badge: 'Throughput',
    summary: 'Paged slot scheduling for high-concurrency multi-client serving.',
    tags: ['serve', 'batching', 'throughput'],
    values: {
      continuous_batch: 'true',
      cb_max_slots: '8',
      cb_max_queue_depth: '256',
      cb_block_size: '32',
      max_concurrent: '32',
    },
  },
  {
    id: 'moe-ssd-offload',
    label: 'MoE SSD Offload',
    badge: 'Low VRAM',
    summary: 'Automatic layer residency with SLRU expert caching and async SSD prefetching.',
    tags: ['serve', 'moe', 'low-memory'],
    visible_when: 'model.moe',
    values: {
      auto_layers: 'true',
      expert_prefetch: 'auto',
      expert_cache_policy: 'slru',
      no_kv_quant: 'false',
      cache_limit: '256',
    },
  },
];

export function recipesFor<K extends JobKey>(kind: K): readonly TrainingRecipe<K>[] {
  switch (kind) {
    case 'train':
      return TRAIN_RECIPES as readonly TrainingRecipe<K>[];
    case 'grpo':
      return GRPO_RECIPES as readonly TrainingRecipe<K>[];
    case 'preference':
      return PREFERENCE_RECIPES as readonly TrainingRecipe<K>[];
    case 'serve':
      return SERVE_RECIPES as readonly TrainingRecipe<K>[];
    default:
      return [];
  }
}

export function fromJobRecipe<K extends JobKey>(recipe: JobRecipe): TrainingRecipe<K> {
  return {
    id: recipe.id,
    label: recipe.name,
    badge: recipe.badge ?? undefined,
    summary: recipe.description,
    tags: recipe.tags,
    visible_when: recipe.visible_when ?? null,
    values: recipe.overrides as Partial<Record<JobFields[K], string>>,
  };
}

export function filterRecipesByProfile<K extends JobKey>(
  recipes: readonly TrainingRecipe<K>[],
  profile: ModelProfile | null | undefined,
): TrainingRecipe<K>[] {
  const profiles = profile ? { model: profile } : {};
  return recipes.filter((r) => evaluateVisibleWhen(r.visible_when, {}, profiles));
}

/** Load canonical recipes via backend IPC, falling back to static presets in browser preview. */
export async function loadRecipesFor<K extends JobKey>(
  kind: K,
): Promise<TrainingRecipe<K>[]> {
  if (isTauriRuntime()) {
    try {
      const remote = await listJobRecipes(kind);
      if (Array.isArray(remote) && remote.length > 0) {
        return remote.map((r) => fromJobRecipe<K>(r));
      }
    } catch {
      // Fall back to static presets when backend command is unavailable.
    }
  }
  return [...recipesFor(kind)];
}

const PRESERVED_FIELDS = ['model', 'dataset', 'eval_dataset', 'output_dir'] as const;

/** Apply a recipe from form defaults while keeping already-chosen paths. */
export function applyRecipe<K extends JobKey>(
  form: FormInfo,
  recipe: TrainingRecipe<K>,
  currentValues: Record<string, string>,
): Record<string, string> {
  const next = defaultsOf(form);
  for (const field of PRESERVED_FIELDS) {
    const existing = currentValues[field];
    if (field in next && typeof existing === 'string' && existing.trim() !== '') {
      next[field] = existing;
    }
  }
  for (const [key, val] of Object.entries(recipe.values)) {
    if (key in next && typeof val === 'string') {
      next[key] = val;
    }
  }
  return next;
}
