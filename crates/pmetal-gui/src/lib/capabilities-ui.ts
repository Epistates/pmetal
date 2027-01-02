import type { ModelProfile } from './api.js';

export interface CapabilityChip {
  label: string;
  tone: 'teal' | 'amber' | 'emerald' | 'rose' | 'neutral';
  title?: string;
}

/** Canonical capability chips rendered in model pickers, inspectors, and forms. */
export function capabilityChips(profile: ModelProfile | null | undefined): CapabilityChip[] {
  if (!profile || profile.category === 'unknown') return [];
  if (profile.category === 'refused') {
    return [
      {
        label: 'Unsupported',
        tone: 'rose',
        title: profile.unsupported_reason ?? 'Architecture not supported',
      },
    ];
  }
  const caps = profile.capabilities;
  const out: CapabilityChip[] = [];
  if (caps.direct_metal) out.push({ label: 'Direct Metal', tone: 'teal' });
  if (caps.native_engine) out.push({ label: 'Native Engine', tone: 'teal' });
  if (caps.thinking) out.push({ label: 'Thinking', tone: 'emerald' });
  if (caps.moe) out.push({ label: 'MoE', tone: 'amber' });
  if (caps.chat_vision || caps.vision) out.push({ label: 'Vision', tone: 'emerald' });
  if (caps.ple) out.push({ label: 'PLE', tone: 'amber' });
  if (caps.looped_depth) out.push({ label: 'Looped', tone: 'neutral' });
  if (caps.audio_input || profile.category === 'tts' || profile.category === 'asr') {
    out.push({ label: 'Audio', tone: 'emerald' });
  }
  if (profile.quantized) out.push({ label: 'Quantized', tone: 'amber' });
  if (caps.mtp) out.push({ label: 'MTP', tone: 'neutral' });
  if (caps.dflash) out.push({ label: 'DFlash', tone: 'neutral' });
  if (caps.ane) out.push({ label: 'ANE', tone: 'teal' });
  return out;
}

export function chipToneClass(tone: CapabilityChip['tone']): string {
  switch (tone) {
    case 'teal':
      return 'badge-primary';
    case 'emerald':
      return 'badge-success';
    case 'amber':
      return 'badge-warning';
    case 'rose':
      return 'badge-danger';
    default:
      return 'badge-neutral';
  }
}

export type ModelFilterCategory =
  | 'all'
  | 'llm'
  | 'vlm'
  | 'audio'
  | 'image'
  | 'video'
  | 'embedding'
  | 'adapter'
  | 'other';

export const MODEL_CATEGORY_FILTERS: readonly { id: ModelFilterCategory; label: string }[] = [
  { id: 'all', label: 'All' },
  { id: 'llm', label: 'LLM' },
  { id: 'vlm', label: 'VLM' },
  { id: 'audio', label: 'Audio' },
  { id: 'image', label: 'Image' },
  { id: 'video', label: 'Video' },
  { id: 'embedding', label: 'Embedding' },
  { id: 'adapter', label: 'Adapter' },
  { id: 'other', label: 'Other' },
];

export function matchesCategoryFilter(
  category: ModelProfile['category'] | undefined,
  isAdapter: boolean,
  filter: ModelFilterCategory,
): boolean {
  if (filter === 'all') return true;
  if (filter === 'adapter') return isAdapter || category === 'adapter';
  if (filter === 'llm') return category === 'llm' || category === 'diffusion_lm';
  if (filter === 'vlm') return category === 'vlm';
  if (filter === 'audio') {
    return (
      category === 'tts' ||
      category === 'asr' ||
      category === 'forced_aligner' ||
      category === 'vocoder' ||
      category === 'music'
    );
  }
  if (filter === 'image') return category === 'image_gen' || category === 'image_sr';
  if (filter === 'video') return category === 'video';
  if (filter === 'embedding') return category === 'embedding';
  return (
    category === 'decision' ||
    category === 'drafter' ||
    category === 'refused' ||
    category === 'unknown' ||
    !category
  );
}
