import type { FormInfo, JobKey } from './api.js';
import { defaultsOf } from './forms.js';
import type { JobFields } from './specs.generated.js';

export interface TrainingRecipe<K extends JobKey = JobKey> {
  id: string;
  label: string;
  badge?: string;
  summary: string;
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
    id: 'full-finetune',
    label: 'Full Fine-Tune',
    badge: 'Max Capacity',
    summary: 'Updates all weights directly with Cut Cross-Entropy and gradient checkpointing.',
    values: {
      full_finetune: 'true',
      cut_cross_entropy: 'true',
      no_gradient_checkpointing: 'false',
      quantization: 'none',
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

export function recipesFor<K extends JobKey>(kind: K): readonly TrainingRecipe<K>[] {
  switch (kind) {
    case 'train':
      return TRAIN_RECIPES as readonly TrainingRecipe<K>[];
    case 'grpo':
      return GRPO_RECIPES as readonly TrainingRecipe<K>[];
    case 'preference':
      return PREFERENCE_RECIPES as readonly TrainingRecipe<K>[];
    default:
      return [];
  }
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
