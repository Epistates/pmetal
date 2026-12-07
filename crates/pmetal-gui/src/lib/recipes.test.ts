import { describe, expect, test } from 'bun:test';
import type { FieldInfo, FormInfo, JobKey } from './api';
import { applyRecipe, recipesFor } from './recipes';

function field(name: string, def = ''): FieldInfo {
  return {
    name,
    label: name,
    help: null,
    group: 'Training',
    input: { type: 'text' },
    required: false,
    list: false,
    optional: false,
    default: def,
  };
}

function mockForm(key: JobKey, names: string[]): FormInfo {
  return {
    key,
    label: key,
    description: '',
    subcommand: key,
    fields: names.map((n) => field(n)),
  };
}

describe('recipesFor', () => {
  test('provides built-in recipes for train, grpo, and preference', () => {
    expect(recipesFor('train').length).toBeGreaterThanOrEqual(4);
    expect(recipesFor('grpo').length).toBeGreaterThanOrEqual(2);
    expect(recipesFor('preference').length).toBeGreaterThanOrEqual(3);
    expect(recipesFor('fuse')).toEqual([]);
  });

  test('only targets documented fields on each recipe', () => {
    const trainAllowed = new Set<string>([
      'auto_fit',
      'cut_cross_entropy',
      'lora_r',
      'lora_alpha',
      'quantization',
      'double_quant',
      'no_gradient_checkpointing',
      'optimizer',
      'learning_rate',
      'epochs',
      'no_sequence_packing',
      'full_finetune',
      'batch_size',
      'gradient_accumulation_steps',
      'dora',
      'rslora',
      'loraplus_lr_ratio',
    ]);
    for (const r of recipesFor('train')) {
      for (const k of Object.keys(r.values)) {
        expect(trainAllowed.has(k)).toBe(true);
      }
    }
  });
});

describe('applyRecipe', () => {
  test('preserves chosen model and dataset paths while resetting stale recipe overrides', () => {
    const form = mockForm('train', [
      'model',
      'dataset',
      'output_dir',
      'quantization',
      'double_quant',
      'optimizer',
      'full_finetune',
      'lora_r',
      'lora_alpha',
      'cut_cross_entropy',
      'no_gradient_checkpointing',
      'batch_size',
      'gradient_accumulation_steps',
    ]);
    const current = {
      model: 'Qwen/Qwen3-4B',
      dataset: '/tmp/docs.jsonl',
      output_dir: '/tmp/out',
      full_finetune: 'true',
      quantization: 'none',
    };
    const qlora = recipesFor('train').find((r) => r.id === 'low-vram-qlora')!;
    const applied = applyRecipe(form, qlora, current);
    expect(applied.model).toBe('Qwen/Qwen3-4B');
    expect(applied.dataset).toBe('/tmp/docs.jsonl');
    expect(applied.output_dir).toBe('/tmp/out');
    expect(applied.quantization).toBe('nf4');
    expect(applied.double_quant).toBe('true');
    expect(applied.full_finetune).toBe('false');
  });
});
