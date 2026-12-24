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

/**
 * Evaluate a `#[job(visible_when = "...")]` expression against current form
 * values and resolved model profiles.
 */
export function evaluateVisibleWhen(
  expr: string | null | undefined,
  values: Record<string, string>,
  profiles: Record<string, ModelProfile | null | undefined> = {},
): boolean {
  if (!expr || !expr.trim()) return true;
  return evalOr(expr.trim(), values, profiles);
}

function splitTopLevel(expr: string, op: string): string[] {
  const parts: string[] = [];
  let depth = 0;
  let inQuote = false;
  let start = 0;
  for (let i = 0; i < expr.length; i++) {
    const ch = expr[i];
    if (ch === '"' && expr[i - 1] !== '\\') inQuote = !inQuote;
    if (inQuote) continue;
    if (ch === '(') depth++;
    else if (ch === ')') depth = Math.max(0, depth - 1);
    else if (depth === 0 && expr.startsWith(op, i)) {
      parts.push(expr.slice(start, i).trim());
      i += op.length - 1;
      start = i + 1;
    }
  }
  parts.push(expr.slice(start).trim());
  return parts.filter(Boolean);
}

function stripOuterParens(expr: string): string {
  const trimmed = expr.trim();
  if (!trimmed.startsWith('(') || !trimmed.endsWith(')')) return trimmed;
  let depth = 0;
  let inQuote = false;
  for (let i = 0; i < trimmed.length; i++) {
    const ch = trimmed[i];
    if (ch === '"' && trimmed[i - 1] !== '\\') inQuote = !inQuote;
    if (inQuote) continue;
    if (ch === '(') depth++;
    else if (ch === ')') {
      depth--;
      if (depth === 0 && i < trimmed.length - 1) return trimmed;
    }
  }
  return trimmed.slice(1, -1).trim();
}

function evalOr(
  expr: string,
  values: Record<string, string>,
  profiles: Record<string, ModelProfile | null | undefined>,
): boolean {
  const s = stripOuterParens(expr);
  const branches = splitTopLevel(s, '||');
  if (branches.length > 1) {
    return branches.some((b) => evalAnd(b, values, profiles));
  }
  return evalAnd(s, values, profiles);
}

function evalAnd(
  expr: string,
  values: Record<string, string>,
  profiles: Record<string, ModelProfile | null | undefined>,
): boolean {
  const s = stripOuterParens(expr);
  const parts = splitTopLevel(s, '&&');
  if (parts.length > 1) {
    return parts.every((p) => evalOr(p, values, profiles));
  }
  return evalAtom(s, values, profiles);
}

function unquote(v: string): string {
  const s = v.trim();
  if (
    ((s.startsWith('"') && s.endsWith('"')) || (s.startsWith("'") && s.endsWith("'"))) &&
    s.length >= 2
  ) {
    return s.slice(1, -1);
  }
  return s;
}

function evalAtom(
  atom: string,
  values: Record<string, string>,
  profiles: Record<string, ModelProfile | null | undefined>,
): boolean {
  const inMatch = /^([a-zA-Z0-9_]+)\s+in\s+(.+)$/.exec(atom);
  if (inMatch) {
    const [, lhs, rhs] = inMatch;
    const current = (values[lhs] ?? '').trim();
    const choices = rhs
      .split(',')
      .map((s) => unquote(s).trim())
      .filter(Boolean);
    return choices.includes(current);
  }
  if (atom.includes('!=')) {
    const [lhs, rhs] = atom.split('!=', 2).map((s) => s.trim());
    return (values[lhs] ?? '').trim() !== unquote(rhs);
  }
  if (atom.includes('==')) {
    const [lhs, rhs] = atom.split('==', 2).map((s) => s.trim());
    return (values[lhs] ?? '').trim() === unquote(rhs);
  }
  if (atom.startsWith('model.')) {
    const prop = atom.slice('model.'.length) as keyof ModelProfile['capabilities'];
    const profile = profiles.model ?? profiles.target ?? profiles.student;
    if (!profile || profile.category === 'unknown') {
      // Unknown / not-yet-selected model stays permissive so uncached Hub IDs
      // still expose parameters unless known to be inapplicable.
      return true;
    }
    const raw = profile.capabilities?.[prop];
    return typeof raw === 'boolean' ? raw : Boolean(raw);
  }
  if (atom.startsWith('!')) {
    return !evalAtom(atom.slice(1).trim(), values, profiles);
  }
  const val = (values[atom] ?? '').trim().toLowerCase();
  return val === 'true' || (val !== '' && val !== 'false' && val !== '0');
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
