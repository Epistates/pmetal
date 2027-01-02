import { describe, expect, test } from 'bun:test';
import type { FieldInfo, FormInfo, ModelCapabilities, ModelProfile } from './api';
import {
  changedFields,
  defaultsOf,
  evaluateVisibleWhen,
  groupsOf,
  isColumnField,
  isLocalPath,
  looksLikeHubId,
  matchesFilter,
  modelMatchesAccepts,
  seqLenField,
} from './forms';

function profileOf(
  category: ModelProfile['category'],
  caps: Partial<ModelCapabilities> = {},
  quantized = false,
): ModelProfile {
  return {
    category,
    family: 'TestFamily',
    architecture: null,
    weights: 'SafeTensors',
    quantized,
    supported_jobs: [],
    unsupported_reason: null,
    capabilities: {
      chat: false,
      serve: false,
      sft: false,
      full_finetune: false,
      ane: false,
      vision: false,
      chat_vision: false,
      video_input: false,
      audio_input: false,
      moe: false,
      ple: false,
      mtp: false,
      dflash: false,
      looped_depth: false,
      packed_seq: false,
      gguf_export: false,
      reasoning_effort: false,
      thinking: false,
      direct_metal: false,
      native_engine: false,
      embedding: false,
      decision: false,
      diffusion_lm: false,
      tts_variant: null,
      tts_size: null,
      takes_instructions: false,
      takes_voice: false,
      takes_reference: false,
      takes_speed: false,
      takes_tts_sampling: false,
      takes_tts_language: false,
      voices: [],
      languages: [],
      asr_variant: null,
      native_alignment: false,
      supports_prompt: false,
      supports_aligner: false,
      supports_dictation_mode: false,
      supports_asr_train: false,
      image_variant: null,
      supports_img2img: false,
      supports_guidance_embeds: false,
      video_variant: null,
      dimension_divisor: null,
      supports_image_cond: false,
      requires_image_cond: false,
      supports_last_image: false,
      dual_guidance: false,
      ...caps,
    },
  };
}

function field(name: string, over: Partial<FieldInfo> = {}): FieldInfo {
  return {
    name,
    label: name.replace(/_/g, ' '),
    help: null,
    group: 'Training',
    input: { type: 'text' },
    required: false,
    list: false,
    optional: false,
    default: '',
    ...over,
  };
}

const form: FormInfo = {
  key: 'train',
  label: 'Fine-tune',
  description: '',
  subcommand: 'train',
  fields: [
    field('model', { group: 'Model', required: true, input: { type: 'model' } }),
    field('dataset', { group: 'Model', required: true, input: { type: 'dataset' } }),
    field('epochs', { default: '3', input: { type: 'integer', min: 1, max: 100 } }),
    field('learning_rate', { default: '0.0002', group: 'Optimization' }),
    field('max_seq_len', { default: '2048', group: 'Optimization' }),
    field('text_column', { optional: true, group: 'Data' }),
  ],
};

describe('defaultsOf', () => {
  test('is exactly the text the backend sent for each field', () => {
    expect(defaultsOf(form)).toEqual({
      model: '',
      dataset: '',
      epochs: '3',
      learning_rate: '0.0002',
      max_seq_len: '2048',
      text_column: '',
    });
  });
});

describe('groupsOf', () => {
  test('keeps the order groups first appear in, and marks the ones with a required field', () => {
    const groups = groupsOf(form);
    expect(groups.map((g) => g.name)).toEqual(['Model', 'Training', 'Optimization', 'Data']);
    expect(groups.map((g) => g.required)).toEqual([true, false, false, false]);
  });

  test('leaves out hidden fields and a group left empty by it', () => {
    const groups = groupsOf(form, ['text_column']);
    expect(groups.map((g) => g.name)).not.toContain('Data');
  });
});

describe('matchesFilter', () => {
  test('matches the label, the name, the help and the group, ignoring case', () => {
    const f = field('learning_rate', { label: 'Learning Rate', help: 'Peak step size' });
    expect(matchesFilter(f, '')).toBe(true);
    expect(matchesFilter(f, 'LEARNING')).toBe(true);
    expect(matchesFilter(f, 'step size')).toBe(true);
    expect(matchesFilter(f, 'training')).toBe(true);
    expect(matchesFilter(f, 'dropout')).toBe(false);
  });
});

describe('changedFields', () => {
  test('lists only fields whose text is not the default', () => {
    const values = { ...defaultsOf(form), epochs: '5', model: 'Qwen/Qwen3-0.6B' };
    expect(changedFields(form, values).map((f) => f.name)).toEqual(['model', 'epochs']);
  });
});

describe('helpers', () => {
  test('column fields are found by name', () => {
    for (const name of ['text_column', 'text_columns', 'prompt_column', 'response_column']) {
      expect(isColumnField(name)).toBe(true);
    }
    for (const name of ['column_separator', 'columns_total', 'model']) {
      expect(isColumnField(name)).toBe(false);
    }
  });

  test('the longest-sequence field is whichever the form has', () => {
    expect(seqLenField(form)).toBe('max_seq_len');
    expect(seqLenField({ ...form, fields: [field('seq_len')] })).toBe('seq_len');
    expect(seqLenField({ ...form, fields: [field('epochs')] })).toBeNull();
  });

  test('a Hub id is owner/name, optionally with a quantization after a colon', () => {
    expect(looksLikeHubId('Qwen/Qwen3-0.6B')).toBe(true);
    expect(looksLikeHubId('acme/gemma-3-GGUF:Q4_K_M')).toBe(true);
    expect(looksLikeHubId('Qwen/')).toBe(false);
    expect(looksLikeHubId('Qwen')).toBe(false);
    expect(looksLikeHubId('/models/mine')).toBe(false);
  });

  test('only a full path is a path on disk', () => {
    expect(isLocalPath('/data/train.jsonl')).toBe(true);
    expect(isLocalPath('  /data ')).toBe(true);
    expect(isLocalPath('tatsu-lab/alpaca')).toBe(false);
    expect(isLocalPath('~/data')).toBe(false);
  });
});

describe('model capability filtering and visibility', () => {
  test('modelMatchesAccepts blocks refused models and isolates categories', () => {
    const llm = profileOf('llm', { chat: true, moe: true, gguf_export: true });
    const kokoro = profileOf('tts', { takes_voice: true, takes_speed: true });
    const refused = profileOf('refused');

    expect(modelMatchesAccepts(refused, 'any_chat')).toBe(false);
    expect(modelMatchesAccepts(refused, null)).toBe(false);
    expect(modelMatchesAccepts(kokoro, 'tts')).toBe(true);
    expect(modelMatchesAccepts(kokoro, 'any_chat')).toBe(false);
    expect(modelMatchesAccepts(kokoro, 'causal_or_vlm')).toBe(false);
    expect(modelMatchesAccepts(profileOf('embedding'), 'serve')).toBe(true);
    expect(modelMatchesAccepts(profileOf('embedding'), 'eval')).toBe(false);
    expect(modelMatchesAccepts(kokoro, 'serve')).toBe(false);
    expect(modelMatchesAccepts(llm, 'tts')).toBe(false);
    expect(modelMatchesAccepts(llm, 'moe')).toBe(true);
    expect(modelMatchesAccepts(llm, 'quantizable')).toBe(true);
  });

  test('evaluateVisibleWhen handles boolean caps, quoted empty strings, and `in` clauses', () => {
    const kokoro = profileOf('tts', {
      takes_voice: true,
      takes_speed: true,
      takes_reference: false,
      takes_tts_sampling: false,
    });

    expect(evaluateVisibleWhen('model.takes_voice', { model: 'kokoro' }, { model: kokoro })).toBe(true);
    expect(evaluateVisibleWhen('model.takes_speed', { model: 'kokoro' }, { model: kokoro })).toBe(true);
    expect(evaluateVisibleWhen('model.takes_reference', { model: 'kokoro' }, { model: kokoro })).toBe(false);
    expect(
      evaluateVisibleWhen(
        'full_finetune == false && quantization in nf4,fp4,mxfp4,int8',
        { full_finetune: 'false', quantization: 'nf4' },
        {},
      ),
    ).toBe(true);
    expect(
      evaluateVisibleWhen(
        'full_finetune == false && quantization in nf4,fp4,mxfp4,int8',
        { full_finetune: 'false', quantization: 'none' },
        {},
      ),
    ).toBe(false);
    expect(evaluateVisibleWhen("input != ''", { input: '' }, {})).toBe(false);
    expect(evaluateVisibleWhen("input != ''", { input: '/tmp/in.png' }, {})).toBe(true);
  });

  test('evaluateVisibleWhen enforces Rust grammar precedence, parens, negation, and quotes', () => {
    const vals = { a: 'false', b: 'true', c: 'false', mode: 'x,y', empty: '' };
    // `!` > `&&` > `||`: true || (false && false) -> true
    expect(evaluateVisibleWhen('b || a && c', vals, {})).toBe(true);
    // `(true || false) && false` -> false
    expect(evaluateVisibleWhen('(b || a) && c', vals, {})).toBe(false);
    // `!` binds tighter than `&&`: (!a) && b -> true
    expect(evaluateVisibleWhen('!a && b', vals, {})).toBe(true);
    expect(evaluateVisibleWhen('!(a || c)', vals, {})).toBe(true);
    expect(evaluateVisibleWhen('!!b', vals, {})).toBe(true);
    // `!=` is NOT unary `!`
    expect(evaluateVisibleWhen("empty != ''", vals, {})).toBe(false);
    expect(evaluateVisibleWhen("mode != 'z'", vals, {})).toBe(true);
    // Quote-aware CSV list in `in`
    expect(evaluateVisibleWhen(`mode in "x,y",'other'`, vals, {})).toBe(true);
    expect(evaluateVisibleWhen(`mode in 'x', 'y'`, vals, {})).toBe(false);
    // Empty/null expr -> true
    expect(evaluateVisibleWhen('', vals, {})).toBe(true);
    expect(evaluateVisibleWhen('   ', vals, {})).toBe(true);
    expect(evaluateVisibleWhen(null, vals, {})).toBe(true);
    expect(evaluateVisibleWhen(undefined, vals, {})).toBe(true);
    // Non-model bare truthiness
    expect(evaluateVisibleWhen('zero', { zero: '0' }, {})).toBe(false);
    expect(evaluateVisibleWhen('num', { num: '42' }, {})).toBe(true);
    expect(evaluateVisibleWhen('upper', { upper: 'TRUE' }, {})).toBe(true);
    expect(evaluateVisibleWhen('missing', {}, {})).toBe(false);
  });

  test('evaluateVisibleWhen fails closed on syntax errors and unknown model.* keys', () => {
    const llm = profileOf('llm', { thinking: true, direct_metal: true, native_engine: true }, true);
    // Unknown model.* fails closed even when profile is absent or unknown
    expect(evaluateVisibleWhen('model.does_not_exist', {}, {})).toBe(false);
    expect(evaluateVisibleWhen('model.does_not_exist', {}, { model: profileOf('unknown') })).toBe(false);
    expect(evaluateVisibleWhen('model.does_not_exist', {}, { model: llm })).toBe(false);
    // Known model.* keys are permissive when profile is absent or unknown
    expect(evaluateVisibleWhen('model.thinking', {}, {})).toBe(true);
    expect(evaluateVisibleWhen('model.direct_metal', {}, { model: profileOf('unknown') })).toBe(true);
    // Syntax errors fail closed
    for (const bad of ['(a', 'a &&', '|| b', "a == 'unclosed", 'a in', 'a ==', 'a b c', '()']) {
      expect(evaluateVisibleWhen(bad, { a: 'true', b: 'true' }, { model: llm })).toBe(false);
    }
    // New capability flags + profile.quantized
    expect(evaluateVisibleWhen('model.thinking && model.direct_metal && model.native_engine', {}, { model: llm })).toBe(true);
    expect(evaluateVisibleWhen('model.quantized == true', {}, { model: llm })).toBe(true);
    expect(evaluateVisibleWhen('model.quantized == false', {}, { model: llm })).toBe(false);
    expect(evaluateVisibleWhen('model.quantized == maybe', {}, { model: llm })).toBe(false);
    expect(evaluateVisibleWhen('model.quantized in true,yes', {}, { model: llm })).toBe(true);
    expect(evaluateVisibleWhen('model.quantized != false', {}, { model: llm })).toBe(true);
    expect(evaluateVisibleWhen('model.quantized != foo', {}, { model: llm })).toBe(false);
    // Enum string keys: bare -> false; == / != / in compare snake_case
    expect(evaluateVisibleWhen('model.category', {}, { model: llm })).toBe(false);
    expect(evaluateVisibleWhen("model.category == 'llm'", {}, { model: llm })).toBe(true);
    expect(evaluateVisibleWhen('model.category in llm,vlm', {}, { model: llm })).toBe(true);
    expect(evaluateVisibleWhen("model.category != 'vlm'", {}, { model: llm })).toBe(true);
    const tts = profileOf('tts', { tts_variant: 'qwen3_base' });
    expect(evaluateVisibleWhen('model.tts_variant == qwen3_base', {}, { model: tts })).toBe(true);
    expect(evaluateVisibleWhen('model.tts_variant', {}, { model: tts })).toBe(false);
  });
});
