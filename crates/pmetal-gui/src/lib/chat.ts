import type {
  ChatMetrics,
  ChatTurn,
  InferSpec,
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
  fp8: boolean;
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
  moeTopK: number | null;
  moeNormRescale: boolean;
  loopLayers: string;
  adaptiveVerify: boolean;
  pld: boolean;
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
    fp8: false,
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
    moeTopK: null,
    moeNormRescale: false,
    loopLayers: '',
    adaptiveVerify: false,
    pld: false,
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
  showAneControls: boolean;
  showMtpControls: boolean;
  showMoeControls: boolean;
  showPleControls: boolean;
  showLoopControls: boolean;
  showVisionInput: boolean;
  showVideoInput: boolean;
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
    fp8: p.fp8 || undefined,
    no_thinking: p.noThinking || undefined,
    hide_thinking: p.hideThinking || undefined,
    reasoning_effort: p.reasoningEffort || undefined,
    no_preserve_thinking: p.noPreserveThinking || undefined,
    detect_repetition: p.detectRepetition || undefined,
    mode: p.samplingMode !== 'auto' ? p.samplingMode : undefined,
    backend: p.backend !== 'auto' ? p.backend : undefined,
    ane_weights: p.aneWeights !== 'int8' ? p.aneWeights : undefined,
    ane_max_seq_len: p.aneMaxSeqLen ?? undefined,
    draft_model: p.draftModel.trim() || undefined,
    mtp: p.mtp || undefined,
    mtp_model: p.mtpModel.trim() || undefined,
    mtp_draft_tokens: p.mtpDraftTokens ?? undefined,
    experts_dir: p.expertsDir || undefined,
    kv_quant:
      p.kvQuant === 'tq4'
        ? 4
        : p.kvQuant === 'tq8'
          ? 8
          : p.kvQuant === 'auto' || p.kvQuant === '0' || p.kvQuant.startsWith('tq')
            ? undefined
            : parseInt(p.kvQuant),
    kv_k_bits: p.kvKBits ?? undefined,
    kv_v_bits: p.kvVBits ?? undefined,
    kv_group_size: p.kvGroupSize ?? undefined,
    kv_qjl: p.kvQjl || undefined,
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
    moe_top_k: v.showMoeControls && p.moeTopK != null ? p.moeTopK : undefined,
    moe_norm_rescale: v.showMoeControls && p.moeNormRescale ? true : undefined,
    loop_layers: v.showLoopControls && p.loopLayers.trim() ? p.loopLayers.trim() : undefined,
    adaptive_verify: p.adaptiveVerify || undefined,
    pld: p.pld || undefined,
    thinking_budget: p.thinkingBudget ?? undefined,
    top_logits: p.topLogits ?? undefined,
    benchmark: p.benchmark || undefined,
  };
}
