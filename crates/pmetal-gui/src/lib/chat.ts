import type {
  ChatMetrics,
  ChatTurn,
  InferSpec,
  ModelProfile,
  ParsedToolCall,
  ToolExecResult,
} from './api.js';

export const DEFAULT_MAX_TOKENS = 1024;
export const MAX_AGENT_TURNS = 6;
export const TRUNCATED_THINKING_REPLY =
  '[Response truncated - model was still thinking. Disable thinking or increase Max Tokens.]';

export interface AbSide {
  content: string;
  thinking?: string;
  isStreaming: boolean;
  metrics?: ChatMetrics;
  error?: string;
}

export interface ChatMessage {
  role: 'user' | 'assistant' | 'tool';
  content: string;
  thinking?: string;
  isStreaming?: boolean;
  metrics?: ChatMetrics;
  tool_calls?: ParsedToolCall[];
  toolStatus?: Record<string, 'pending' | 'running' | 'done' | 'skipped'>;
  toolResults?: Record<string, ToolExecResult>;
  tool_call_id?: string;
  tool_name?: string;
  agentTurn?: number;
  abBase?: AbSide;
}

export interface ChatParamsState {
  temperature: number | null;
  topK: number | null;
  topP: number | null;
  maxTokens: number;
  repetitionPenalty: number | null;
  minP: number | null;
  frequencyPenalty: number | null;
  presencePenalty: number | null;
  seed: number | null;
  stopTokens: string;
  jsonMode: boolean;
  fp8: boolean;
  isq: string;
  isqImatrix: string;
  autoLayers: boolean;
  residentLayers: number | null;
  noThinking: boolean;
  hideThinking: boolean;
  reasoningEffort: string;
  noPreserveThinking: boolean;
  detectRepetition: boolean;
  samplingMode: NonNullable<InferSpec['mode']>;
  backend: NonNullable<InferSpec['backend']>;
  aneWeights: NonNullable<InferSpec['ane_weights']>;
  aneMaxSeqLen: number | null;
  draftModel: string;
  mtp: boolean;
  mtpModel: string;
  mtpDraftTokens: number | null;
  expertsDir: string;
  expertCacheMb: number | null;
  expertCachePolicy: '' | 'slru' | 'lfu' | 'lru' | 'expected-reuse';
  pinExpertCache: boolean;
  expertPrefetch: '' | 'auto' | 'on' | 'off';
  kvQuant: string;
  kvKBits: number | null;
  kvVBits: number | null;
  kvGroupSize: number | null;
  kvQjl: boolean;
  prefillStepSize: number | null;
  imagePaths: string;
  videoPaths: string;
  chatTemplateKwargs: string;
  pleModel: string;
  pleOffload: '' | 'auto' | 'on' | 'off' | 'disable';
  pleCacheMb: number | null;
  moeTopK: number | null;
  moeNormRescale: boolean;
  loopLayers: string;
  adaptiveVerify: boolean;
  pld: boolean;
  pldDraftTokens: number | null;
  thinkingBudget: number | null;
  topLogits: number | null;
  benchmark: boolean;
}

export function defaultChatParams(): ChatParamsState {
  return {
    temperature: null,
    topK: null,
    topP: null,
    maxTokens: DEFAULT_MAX_TOKENS,
    repetitionPenalty: null,
    minP: null,
    frequencyPenalty: null,
    presencePenalty: null,
    seed: null,
    stopTokens: '',
    jsonMode: false,
    fp8: false,
    isq: '',
    isqImatrix: '',
    autoLayers: false,
    residentLayers: null,
    noThinking: false,
    hideThinking: false,
    reasoningEffort: '',
    noPreserveThinking: false,
    detectRepetition: false,
    samplingMode: 'auto',
    backend: 'auto',
    aneWeights: 'int8',
    aneMaxSeqLen: null,
    draftModel: '',
    mtp: false,
    mtpModel: '',
    mtpDraftTokens: null,
    expertsDir: '',
    expertCacheMb: null,
    expertCachePolicy: '',
    pinExpertCache: false,
    expertPrefetch: '',
    kvQuant: 'auto',
    kvKBits: null,
    kvVBits: null,
    kvGroupSize: null,
    kvQjl: false,
    prefillStepSize: null,
    imagePaths: '',
    videoPaths: '',
    chatTemplateKwargs: '',
    pleModel: '',
    pleOffload: '',
    pleCacheMb: null,
    moeTopK: null,
    moeNormRescale: false,
    loopLayers: '',
    adaptiveVerify: false,
    pld: false,
    pldDraftTokens: null,
    thinkingBudget: null,
    topLogits: null,
    benchmark: false,
  };
}

export function normalizeMaxTokensValue(value: number | null | undefined): number {
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) return DEFAULT_MAX_TOKENS;
  return Math.max(1, Math.floor(parsed));
}

export function parseToolArgs(raw: string): Record<string, unknown> {
  try {
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed)
      ? (parsed as Record<string, unknown>)
      : {};
  } catch {
    return {};
  }
}

export function buildHistoryTurns(messages: readonly ChatMessage[], beforeIdx?: number): ChatTurn[] {
  const slice = beforeIdx == null ? messages : messages.slice(0, beforeIdx);
  const turns: ChatTurn[] = [];
  for (const m of slice) {
    if (m.role === 'user') {
      if (!m.content.trim()) continue;
      turns.push({ role: 'user', content: m.content });
    } else if (m.role === 'assistant') {
      const hasCalls = Boolean(m.tool_calls && m.tool_calls.length > 0);
      if (!m.content.trim() && !hasCalls) continue;
      turns.push({
        role: 'assistant',
        content: m.content,
        reasoning_content: m.thinking ?? undefined,
        tool_calls: hasCalls
          ? m.tool_calls!.map((c) => ({
              id: c.id,
              type: 'function',
              function: { name: c.name, arguments: c.arguments },
            }))
          : undefined,
      });
    } else if (m.role === 'tool' && m.tool_call_id) {
      turns.push({
        role: 'tool',
        content: m.content,
        tool_call_id: m.tool_call_id,
      });
    }
  }
  return turns;
}

export interface ProfileVisibility {
  showReasoningEffort: boolean;
  showThinkingControls: boolean;
  showDirectMetal: boolean;
  showAneControls: boolean;
  showMtpControls: boolean;
  showMoeControls: boolean;
  showPleControls: boolean;
  showLoopControls: boolean;
  showVisionInput: boolean;
  showVideoInput: boolean;
}

export function visibilityForProfile(
  profile: ModelProfile | null | undefined,
  params: Pick<ChatParamsState, 'backend' | 'mtp'>,
): ProfileVisibility {
  const unknown = !profile || profile.category === 'unknown';
  const caps = profile?.capabilities;
  return {
    showReasoningEffort: unknown || Boolean(caps?.reasoning_effort),
    showThinkingControls: unknown || Boolean(caps?.thinking),
    showDirectMetal: unknown || Boolean(caps?.direct_metal) || params.backend === 'direct-metal',
    showAneControls: unknown || Boolean(caps?.ane) || params.backend === 'ane',
    showMtpControls: unknown || Boolean(caps?.mtp) || params.mtp,
    showMoeControls: unknown || Boolean(caps?.moe),
    showPleControls: unknown || Boolean(caps?.ple),
    showLoopControls: unknown || Boolean(caps?.looped_depth),
    showVisionInput: unknown || Boolean(caps?.chat_vision),
    showVideoInput: unknown || Boolean(caps?.video_input),
  };
}

export function buildInferSpec(opts: {
  model: string;
  lora?: string;
  prompt: string;
  systemMessage: string;
  params: ChatParamsState;
  visibility: ProfileVisibility;
}): InferSpec {
  const { model, lora, prompt, systemMessage, params: p, visibility: v } = opts;
  const stops = p.stopTokens
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean);
  const backend =
    p.backend === 'direct-metal' && !v.showDirectMetal
      ? undefined
      : p.backend === 'ane' && !v.showAneControls
        ? undefined
        : p.backend !== 'auto'
          ? p.backend
          : undefined;
  const isqTrimmed = p.isq.trim();
  const isqActive = isqTrimmed !== '' && isqTrimmed !== 'off' && isqTrimmed !== 'none';
  const kvQuantEnabled = p.kvQuant !== '0';
  const pleCacheEnabled = v.showPleControls && p.pleOffload !== 'off' && p.pleOffload !== 'disable';
  const specActive =
    p.draftModel.trim() !== '' || p.pld || (v.showMtpControls && p.mtp);
  return {
    model,
    lora,
    prompt,
    system: systemMessage || undefined,
    temperature: p.temperature ?? undefined,
    top_k: p.topK ?? undefined,
    top_p: p.topP ?? undefined,
    min_p: p.minP,
    max_tokens: normalizeMaxTokensValue(p.maxTokens),
    repetition_penalty: p.repetitionPenalty ?? undefined,
    frequency_penalty: p.frequencyPenalty,
    presence_penalty: p.presencePenalty,
    seed: p.seed,
    stop_token: stops.length > 0 ? stops : undefined,
    json: p.jsonMode || undefined,
    fp8: p.fp8 || undefined,
    isq: isqTrimmed || undefined,
    isq_imatrix: isqActive ? (p.isqImatrix.trim() || undefined) : undefined,
    auto_layers: p.autoLayers || undefined,
    resident_layers: p.autoLayers ? undefined : (p.residentLayers ?? undefined),
    no_thinking: v.showThinkingControls && p.noThinking ? true : undefined,
    hide_thinking: v.showThinkingControls && p.hideThinking ? true : undefined,
    reasoning_effort: v.showReasoningEffort && p.reasoningEffort ? p.reasoningEffort : undefined,
    no_preserve_thinking: v.showThinkingControls && p.noPreserveThinking ? true : undefined,
    thinking_budget: v.showThinkingControls ? (p.thinkingBudget ?? undefined) : undefined,
    detect_repetition: p.detectRepetition || undefined,
    mode: p.samplingMode !== 'auto' ? p.samplingMode : undefined,
    backend,
    ane_weights: v.showAneControls && p.aneWeights !== 'int8' ? p.aneWeights : undefined,
    ane_max_seq_len: v.showAneControls ? (p.aneMaxSeqLen ?? undefined) : undefined,
    draft_model: p.draftModel.trim() || undefined,
    mtp: v.showMtpControls && p.mtp ? true : undefined,
    mtp_model: v.showMtpControls && p.mtpModel.trim() ? p.mtpModel.trim() : undefined,
    mtp_draft_tokens: v.showMtpControls ? (p.mtpDraftTokens ?? undefined) : undefined,
    experts_dir: v.showMoeControls && p.expertsDir.trim() ? p.expertsDir.trim() : undefined,
    expert_cache_mb: v.showMoeControls ? (p.expertCacheMb ?? undefined) : undefined,
    expert_cache_policy:
      v.showMoeControls && p.expertCachePolicy ? p.expertCachePolicy : undefined,
    pin_expert_cache: v.showMoeControls && p.pinExpertCache ? true : undefined,
    expert_prefetch: v.showMoeControls && p.expertPrefetch ? p.expertPrefetch : undefined,
    moe_top_k: v.showMoeControls && p.moeTopK != null ? p.moeTopK : undefined,
    moe_norm_rescale: v.showMoeControls && p.moeNormRescale ? true : undefined,
    kv_quant:
      p.kvQuant === 'tq4'
        ? 4
        : p.kvQuant === 'tq8'
          ? 8
          : p.kvQuant === 'auto' || p.kvQuant === '0' || p.kvQuant.startsWith('tq')
            ? undefined
            : parseInt(p.kvQuant, 10),
    kv_k_bits: kvQuantEnabled ? (p.kvKBits ?? undefined) : undefined,
    kv_v_bits: kvQuantEnabled ? (p.kvVBits ?? undefined) : undefined,
    kv_group_size: kvQuantEnabled ? (p.kvGroupSize ?? undefined) : undefined,
    kv_qjl: kvQuantEnabled && p.kvQjl ? true : undefined,
    no_kv_quant: p.kvQuant === '0' ? true : undefined,
    kv_turboquant:
      p.kvQuant === 'tq4' ||
      p.kvQuant === 'tq8' ||
      p.kvQuant === 'tq2_5' ||
      p.kvQuant === 'tq3_5'
        ? true
        : undefined,
    kv_turboquant_preset:
      p.kvQuant === 'tq2_5' ? 'q2_5' : p.kvQuant === 'tq3_5' ? 'q3_5' : undefined,
    prefill_step_size: p.prefillStepSize ?? undefined,
    image:
      v.showVisionInput && p.imagePaths.trim()
        ? p.imagePaths.split(',').map((s) => s.trim()).filter(Boolean)
        : undefined,
    video:
      v.showVideoInput && p.videoPaths.trim()
        ? p.videoPaths.split(',').map((s) => s.trim()).filter(Boolean)
        : undefined,
    chat_template_kwargs: p.chatTemplateKwargs.trim() || undefined,
    ple_model: v.showPleControls && p.pleModel.trim() ? p.pleModel.trim() : undefined,
    ple_offload: v.showPleControls && p.pleOffload ? p.pleOffload : undefined,
    ple_cache_mb: pleCacheEnabled ? (p.pleCacheMb ?? undefined) : undefined,
    loop_layers: v.showLoopControls && p.loopLayers.trim() ? p.loopLayers.trim() : undefined,
    adaptive_verify: specActive && p.adaptiveVerify ? true : undefined,
    pld: p.pld || undefined,
    pld_draft_tokens: p.pld ? (p.pldDraftTokens ?? undefined) : undefined,
    top_logits: p.topLogits ?? undefined,
    benchmark: p.benchmark || undefined,
  };
}
