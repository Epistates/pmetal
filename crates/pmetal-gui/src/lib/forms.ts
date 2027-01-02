/**
 * Helpers over a job's form (the backend's description of a spec's fields).
 * Nothing here knows a field name, a default or a range: it all arrives in
 * the {@link FormInfo}.
 */

import type { CachedModel, FieldInfo, FormInfo, ModelProfile } from './api';

/** The text each field starts with: the command line's own defaults. */
export function defaultsOf(form: FormInfo): Record<string, string> {
  return Object.fromEntries(form.fields.map((f) => [f.name, f.default]));
}

export interface FieldGroup {
  name: string;
  fields: FieldInfo[];
  /** Has a field that must be filled in. */
  required: boolean;
}

/** The form's fields by group, in the order the groups first appear. */
export function groupsOf(
  form: FormInfo,
  hidden: readonly string[] = [],
  values?: Record<string, string>,
  profiles?: Record<string, ModelProfile | null | undefined>,
): FieldGroup[] {
  const groups: FieldGroup[] = [];
  for (const field of form.fields) {
    if (hidden.includes(field.name)) continue;
    if (values && !evaluateVisibleWhen(field.visible_when, values, profiles ?? {})) continue;
    let group = groups.find((g) => g.name === field.group);
    if (!group) {
      group = { name: field.group, fields: [], required: false };
      groups.push(group);
    }
    group.fields.push(field);
    group.required ||= field.required;
  }
  return groups;
}

/** Filter cached models for a field's `accepts` role token. */
export function modelMatchesAccepts(
  modelOrProfile: CachedModel | ModelProfile | null | undefined,
  accepts: string | null | undefined,
): boolean {
  if (!modelOrProfile) return true;
  const p =
    'capabilities' in modelOrProfile ? modelOrProfile : modelOrProfile.profile;
  if (p?.category === 'refused') return false;
  if (!accepts) return true;
  if (!p) {
    // Fallback when profile is unavailable (e.g., unit test fixtures).
    const model = modelOrProfile as CachedModel;
    if (accepts === 'embedding') return model.model_type === 'embedding';
    if (accepts === 'tts' || accepts === 'asr' || accepts === 'vocoder' || accepts === 'music') {
      return model.model_type === 'audio';
    }
    if (accepts === 'image_gen' || accepts === 'image_sr') return model.model_type === 'image';
    if (accepts === 'video') return model.model_type === 'video';
    return model.model_type === 'text-generation';
  }
  const cat = p.category;
  const caps = p.capabilities;
  switch (accepts) {
    case 'tts':
      return cat === 'tts';
    case 'qwen3_tts_base':
      return cat === 'tts' && caps.tts_variant === 'qwen3_base';
    case 'asr':
      return cat === 'asr';
    case 'qwen3_asr':
      return cat === 'asr' && caps.asr_variant === 'qwen3_asr';
    case 'aligner':
      return cat === 'forced_aligner';
    case 'vocoder':
      return cat === 'vocoder';
    case 'music':
      return cat === 'music';
    case 'image_gen':
      return cat === 'image_gen';
    case 'image_sr':
      return cat === 'image_sr';
    case 'video':
      return cat === 'video';
    case 'decision':
      return cat === 'decision';
    case 'drafter':
      return cat === 'drafter';
    case 'embedding':
      return cat === 'embedding';
    case 'diffusion_lm':
      return cat === 'diffusion_lm';
    case 'causal':
      return cat === 'llm';
    case 'causal_or_vlm':
      return cat === 'llm' || cat === 'vlm';
    case 'any_chat':
      return cat === 'llm' || cat === 'vlm' || cat === 'diffusion_lm';
    case 'moe':
      return (cat === 'llm' || cat === 'vlm') && caps.moe;
    case 'ple_donor':
      return (cat === 'llm' || cat === 'vlm') && caps.ple;
    case 'dflash_target':
      return (cat === 'llm' || cat === 'vlm') && caps.dflash;
    case 'mtp_target':
      return (cat === 'llm' || cat === 'vlm') && caps.mtp;
    case 'serve':
      return cat === 'llm' || cat === 'vlm' || cat === 'decision' || cat === 'embedding';
    case 'eval':
      return cat === 'llm' || cat === 'vlm' || cat === 'decision';
    case 'quantizable':
      return (cat === 'llm' || cat === 'vlm') && caps.gguf_export;
    default:
      return true;
  }
}

const KNOWN_MODEL_BOOL_PROPS = new Set<string>([
  'chat',
  'serve',
  'sft',
  'full_finetune',
  'ane',
  'vision',
  'chat_vision',
  'video_input',
  'audio_input',
  'moe',
  'ple',
  'mtp',
  'dflash',
  'looped_depth',
  'packed_seq',
  'gguf_export',
  'reasoning_effort',
  'thinking',
  'direct_metal',
  'native_engine',
  'quantized',
  'embedding',
  'decision',
  'diffusion_lm',
  'takes_instructions',
  'takes_voice',
  'takes_reference',
  'takes_speed',
  'takes_tts_sampling',
  'takes_tts_language',
  'native_alignment',
  'supports_prompt',
  'supports_aligner',
  'supports_dictation_mode',
  'supports_asr_train',
  'supports_img2img',
  'supports_guidance_embeds',
  'supports_image_cond',
  'requires_image_cond',
  'supports_last_image',
  'dual_guidance',
]);

const KNOWN_MODEL_STR_PROPS = new Set<string>([
  'category',
  'tts_variant',
  'asr_variant',
  'image_variant',
  'video_variant',
]);

function isKnownModelProp(prop: string): boolean {
  return KNOWN_MODEL_BOOL_PROPS.has(prop) || KNOWN_MODEL_STR_PROPS.has(prop);
}

type ModelAttr =
  | { kind: 'bool'; value: boolean }
  | { kind: 'str'; value: string | null };

function readModelAttr(profile: ModelProfile, prop: string): ModelAttr | null {
  if (prop === 'quantized') return { kind: 'bool', value: Boolean(profile.quantized) };
  if (prop === 'category') return { kind: 'str', value: profile.category };
  const caps = profile.capabilities;
  if (!caps) return null;
  if (prop === 'tts_variant') return { kind: 'str', value: caps.tts_variant ?? null };
  if (prop === 'asr_variant') return { kind: 'str', value: caps.asr_variant ?? null };
  if (prop === 'image_variant') return { kind: 'str', value: caps.image_variant ?? null };
  if (prop === 'video_variant') return { kind: 'str', value: caps.video_variant ?? null };
  if (KNOWN_MODEL_BOOL_PROPS.has(prop)) {
    const raw = (caps as unknown as Record<string, unknown>)[prop];
    return typeof raw === 'boolean' ? { kind: 'bool', value: raw } : { kind: 'bool', value: false };
  }
  return null;
}

type AtomOp =
  | { kind: 'truthy' }
  | { kind: 'eq'; rhs: string }
  | { kind: 'ne'; rhs: string }
  | { kind: 'in'; items: string[] };

function unquoteLiteral(s: string): string {
  const t = s.trim();
  if (
    t.length >= 2 &&
    ((t.startsWith('"') && t.endsWith('"')) || (t.startsWith("'") && t.endsWith("'")))
  ) {
    return t.slice(1, -1);
  }
  return t;
}

function splitCsvRespectingQuotes(rhs: string): string[] {
  const items: string[] = [];
  let start = 0;
  let quote: string | null = null;
  for (let i = 0; i < rhs.length; i++) {
    const ch = rhs[i];
    if (quote !== null) {
      if (ch === quote && (i === 0 || rhs[i - 1] !== '\\')) quote = null;
    } else if (ch === '"' || ch === "'") {
      quote = ch;
    } else if (ch === ',') {
      const item = unquoteLiteral(rhs.slice(start, i));
      if (item.length > 0) items.push(item);
      start = i + 1;
    }
  }
  const tail = unquoteLiteral(rhs.slice(start));
  if (tail.length > 0) items.push(tail);
  return items;
}

function parseAtom(raw: string): { key: string; op: AtomOp } | null {
  const atom = raw.trim();
  let keyEnd = atom.length;
  for (let i = 0; i < atom.length; i++) {
    const c = atom.charCodeAt(i);
    const ok =
      (c >= 48 && c <= 57) || // 0-9
      (c >= 65 && c <= 90) || // A-Z
      (c >= 97 && c <= 122) || // a-z
      c === 95 || // _
      c === 46; // .
    if (!ok) {
      keyEnd = i;
      break;
    }
  }
  if (keyEnd === 0) return null;
  const key = atom.slice(0, keyEnd);
  const rest = atom.slice(keyEnd).trimStart();
  if (rest.length === 0) return { key, op: { kind: 'truthy' } };
  if (rest.startsWith('==')) {
    const rhs = rest.slice(2).trim();
    if (rhs.length === 0) return null;
    return { key, op: { kind: 'eq', rhs: unquoteLiteral(rhs) } };
  }
  if (rest.startsWith('!=')) {
    const rhs = rest.slice(2).trim();
    if (rhs.length === 0) return null;
    return { key, op: { kind: 'ne', rhs: unquoteLiteral(rhs) } };
  }
  if (rest.startsWith('in') && rest.length > 2 && /\s/.test(rest[2])) {
    const rhs = rest.slice(2).trim();
    if (rhs.length === 0) return null;
    const items = splitCsvRespectingQuotes(rhs);
    if (items.length === 0) return null;
    return { key, op: { kind: 'in', items } };
  }
  return null;
}

function evalBoolAttr(val: boolean, op: AtomOp): boolean {
  switch (op.kind) {
    case 'truthy':
      return val;
    case 'eq': {
      const l = op.rhs.toLowerCase();
      if (l === 'true') return val;
      if (l === 'false') return !val;
      return false;
    }
    case 'ne': {
      const l = op.rhs.toLowerCase();
      if (l === 'true') return !val;
      if (l === 'false') return val;
      return false;
    }
    case 'in': {
      const cur = val ? 'true' : 'false';
      return op.items.some((opt) => opt.toLowerCase() === cur);
    }
  }
}

function evalAtom(
  atom: string,
  values: Record<string, string>,
  profiles: Record<string, ModelProfile | null | undefined>,
): boolean {
  const parsed = parseAtom(atom);
  if (!parsed) return false;
  const { key, op } = parsed;
  if (key.startsWith('model.')) {
    const prop = key.slice('model.'.length).trim();
    if (!isKnownModelProp(prop)) return false;
    const profile = profiles.model ?? profiles.target ?? profiles.student;
    if (!profile || profile.category === 'unknown') return true;
    const attr = readModelAttr(profile, prop);
    if (!attr) return false;
    if (attr.kind === 'bool') return evalBoolAttr(attr.value, op);
    switch (op.kind) {
      case 'truthy':
        return false;
      case 'eq':
        return attr.value === op.rhs;
      case 'ne':
        return attr.value !== op.rhs;
      case 'in':
        return attr.value !== null && op.items.includes(attr.value);
    }
  }
  const current = (values[key] ?? '').trim();
  switch (op.kind) {
    case 'truthy': {
      const l = current.toLowerCase();
      return l === 'true' || (l !== '' && l !== 'false' && l !== '0');
    }
    case 'eq':
      return current === op.rhs;
    case 'ne':
      return current !== op.rhs;
    case 'in':
      return op.items.includes(current);
  }
}

class VisibleWhenParser {
  pos = 0;
  constructor(
    private readonly input: string,
    private readonly values: Record<string, string>,
    private readonly profiles: Record<string, ModelProfile | null | undefined>,
  ) {}

  private rest(): string {
    return this.input.slice(this.pos);
  }

  private skipWs(): void {
    while (this.pos < this.input.length && /\s/.test(this.input[this.pos])) {
      this.pos++;
    }
  }

  private eat(token: string): boolean {
    this.skipWs();
    if (this.input.startsWith(token, this.pos)) {
      this.pos += token.length;
      return true;
    }
    return false;
  }

  parseOr(): boolean | null {
    let lhs = this.parseAnd();
    if (lhs === null) return null;
    while (this.eat('||')) {
      const rhs = this.parseAnd();
      if (rhs === null) return null;
      lhs = lhs || rhs;
    }
    return lhs;
  }

  private parseAnd(): boolean | null {
    let lhs = this.parseUnary();
    if (lhs === null) return null;
    while (this.eat('&&')) {
      const rhs = this.parseUnary();
      if (rhs === null) return null;
      lhs = lhs && rhs;
    }
    return lhs;
  }

  private parseUnary(): boolean | null {
    this.skipWs();
    const rest = this.rest();
    if (rest.startsWith('!') && !rest.startsWith('!=')) {
      this.pos += 1;
      const inner = this.parseUnary();
      return inner === null ? null : !inner;
    }
    return this.parsePrimary();
  }

  private parsePrimary(): boolean | null {
    this.skipWs();
    if (this.eat('(')) {
      const val = this.parseOr();
      if (val === null || !this.eat(')')) return null;
      return val;
    }
    const start = this.pos;
    let quote: string | null = null;
    while (this.pos < this.input.length) {
      const ch = this.input[this.pos];
      if (quote !== null) {
        if (ch === quote && (this.pos === 0 || this.input[this.pos - 1] !== '\\')) {
          quote = null;
        }
        this.pos++;
        continue;
      }
      if (ch === '"' || ch === "'") {
        quote = ch;
        this.pos++;
        continue;
      }
      if (
        ch === ')' ||
        this.input.startsWith('&&', this.pos) ||
        this.input.startsWith('||', this.pos)
      ) {
        break;
      }
      this.pos++;
    }
    if (quote !== null) return null;
    const atom = this.input.slice(start, this.pos).trim();
    if (atom.length === 0) return null;
    return evalAtom(atom, this.values, this.profiles);
  }

  atEnd(): boolean {
    this.skipWs();
    return this.pos === this.input.length;
  }
}

/**
 * Evaluate a `#[job(visible_when = "...")]` expression against current form
 * values and resolved model profiles. Matches the Rust recursive-descent
 * grammar 1:1 and fails closed (`false`) on parse errors or unknown `model.*` keys.
 */
export function evaluateVisibleWhen(
  expr: string | null | undefined,
  values: Record<string, string>,
  profiles: Record<string, ModelProfile | null | undefined> = {},
): boolean {
  const raw = expr?.trim();
  if (!raw) return true;
  const parser = new VisibleWhenParser(raw, values, profiles);
  const result = parser.parseOr();
  if (result === null || !parser.atEnd()) return false;
  return result;
}

/** Whether `field` matches what a person typed into the filter box. */
export function matchesFilter(field: FieldInfo, filter: string): boolean {
  const needle = filter.trim().toLowerCase();
  if (!needle) return true;
  return [field.label, field.name, field.help ?? '', field.group].some((text) =>
    text.toLowerCase().includes(needle),
  );
}

/** The fields whose text is not the default, for a summary of what was changed. */
export function changedFields(form: FormInfo, values: Record<string, string>): FieldInfo[] {
  return form.fields.filter((f) => (values[f.name] ?? f.default) !== f.default);
}

/** The field a dataset's columns belong to, by name. */
export function isColumnField(name: string): boolean {
  return /(^|_)column(s)?$/.test(name);
}

/** The field that holds the longest sequence, if the form has one. */
export function seqLenField(form: FormInfo): string | null {
  for (const name of [
    'max_seq_len',
    'seq_len',
    'max_length',
    'max_context_len',
    'max_sequence_length',
    'ctx_size',
    'calibration_ctx_size',
  ]) {
    if (form.fields.some((f) => f.name === name)) return name;
  }
  return null;
}

/** Whether `text` is shaped like a Hub repository id (`owner/name`). */
export function looksLikeHubId(text: string): boolean {
  return /^[\w.-]+\/[\w.-]+(:[\w.-]+)?$/.test(text.trim());
}

/** Whether `text` is a full path on disk (as opposed to a Hub id). */
export function isLocalPath(text: string): boolean {
  return text.trim().startsWith('/');
}
