<script lang="ts">
  import { onMount, onDestroy, tick } from 'svelte';
  import { page } from '$app/state';
  import { configStore, modelProfilesStore, modelsStore } from '#lib/stores.svelte.js';
  import {
    allowAssetFile,
    assetUrl,
    streamChat,
    stopChat,
    runSandboxedTool,
    listTrainedAdapters,
    getModelDefaults,
    pickDirectory,
    pickFile,
    errorMessage,
  } from '#lib/api.js';
  import type {
    InferSpec,
    TrainedAdapter,
    ChatMetrics,
    ModelDefaults,
    ModelProfile,
    ParsedToolCall,
    ToolExecResult,
    ChatTurn,
  } from '#lib/api.js';
  import { isLocalPath, looksLikeHubId, modelMatchesAccepts } from '#lib/forms.js';
  import { renderMarkdown } from '#lib/utils.js';

  const DEFAULT_MAX_TOKENS = 1024;
  const MAX_AGENT_TURNS = 6;

  interface AbSide {
    content: string;
    thinking?: string;
    isStreaming: boolean;
    metrics?: ChatMetrics;
    error?: string;
  }

  interface ChatMessage {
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

  // Model config
  let selectedModel = $state('');
  let loraPath = $state('');
  let trainedAdapters = $state<TrainedAdapter[]>([]);
  let loraCustomPath = $state(false);
  let systemMessage = $state('You are a helpful assistant.');

  /** Human-readable label for current config. */
  let configLabel = $derived.by(() => {
    const model = selectedModel ? (selectedModel.split('/').pop() ?? selectedModel) : '';
    if (!loraPath) return model;
    const adapter = trainedAdapters.find(a => a.path === loraPath);
    if (adapter) return adapter.name;
    // Custom path fallback
    const adapterShort = loraPath.split('/').pop() ?? 'LoRA';
    return `${model} + ${adapterShort}`;
  });

  // Generation param overrides (null = let model / --mode preset decide)
  let temperature = $state<number | null>(null);
  let topK = $state<number | null>(null);
  let topP = $state<number | null>(null);
  let maxTokens = $state(DEFAULT_MAX_TOKENS);
  let repetitionPenalty = $state<number | null>(null);
  let minP = $state<number | null>(null);
  let frequencyPenalty = $state<number | null>(null);
  let presencePenalty = $state<number | null>(null);
  let seed = $state<number | null>(null);
  let fp8 = $state(false);
  let enableWebSearch = $state(false);
  let enablePython = $state(false);
  let enableBash = $state(false);
  let toolApprovalMode = $state<'ask' | 'auto'>('ask');
  let compareAb = $state(false);
  let noThinking = $state(false);
  let hideThinking = $state(false);
  let reasoningEffort = $state(''); // '' = the chat template's default
  let noPreserveThinking = $state(false);
  let detectRepetition = $state(false);
  let samplingMode = $state<NonNullable<InferSpec['mode']>>('auto');
  let backend = $state<NonNullable<InferSpec['backend']>>('auto');
  let aneWeights = $state<NonNullable<InferSpec['ane_weights']>>('int8');
  let aneMaxSeqLen = $state<number | null>(null);
  let draftModel = $state('');
  let mtp = $state(false);
  let mtpModel = $state('');
  let mtpDraftTokens = $state<number | null>(null);
  let expertsDir = $state('');
  let kvQuant = $state<string>('auto'); // 'auto' | '0' | '4' | '8' | 'tq4' | 'tq8' | 'tq2_5' | 'tq3_5'
  let kvKBits = $state<number | null>(null);
  let kvVBits = $state<number | null>(null);
  let kvGroupSize = $state<number | null>(null);
  let kvQjl = $state(false);
  let prefillStepSize = $state<number | null>(null);
  let imagePaths = $state('');
  let videoPaths = $state('');
  let chatTemplateKwargs = $state('');
  let showParams = $state(false);
  let defaultsSource = $state(''); // which model the current defaults came from
  let resolvedDefaults = $state<ModelDefaults | null>(null);

  function autoPh(value: number | null | undefined, fallback = 'Auto'): string {
    return value == null ? fallback : `Auto (${value})`;
  }

  let autoTuneBadge = $derived.by(() => {
    const d = resolvedDefaults;
    if (!d || !selectedModel) return '';
    const parts: string[] = [];
    if (d.family) parts.push(d.family);
    parts.push(noThinking ? 'instruct' : 'thinking');
    if (d.quant_bits != null) parts.push(`${d.quant_bits}-bit`);
    if (d.temperature != null) parts.push(`t=${d.temperature}`);
    return parts.join(' · ');
  });

  /** Reset sampling overrides when model changes, and re-resolve preset defaults when model/mode/thinking changes. */
  $effect(() => {
    const model = selectedModel;
    const mode = samplingMode;
    const thinking = !noThinking;
    if (!model) {
      defaultsSource = '';
      resolvedDefaults = null;
      return;
    }
    const modelChanged = model !== defaultsSource;
    if (modelChanged) {
      defaultsSource = model;
      temperature = null;
      topK = null;
      topP = null;
      minP = null;
      repetitionPenalty = null;
      frequencyPenalty = null;
      presencePenalty = null;
      maxTokens = DEFAULT_MAX_TOKENS;
    }
    getModelDefaults(model, mode, thinking).then((d) => {
      if (selectedModel !== model || samplingMode !== mode || !noThinking !== thinking) return;
      resolvedDefaults = d;
      if (modelChanged && d.max_new_tokens != null) {
        maxTokens = normalizeMaxTokensValue(d.max_new_tokens);
      }
    }).catch((err) => {
      console.warn('Failed to load model sampling defaults:', err);
    });
  });

  // Chat state
  let messages = $state<ChatMessage[]>([]);
  let userInput = $state('');
  let isGenerating = $state(false);
  let inferenceStatus = $state<'idle' | 'loading' | 'generating' | 'done'>('idle');
  let error = $state<string | null>(null);
  let showThinking = $state(true);
  let expandedThinking = $state(new Set<number>());
  const truncatedThinkingReply =
    '[Response truncated - model was still thinking. Disable thinking or increase Max Tokens.]';

  function toggleThinking(idx: number) {
    expandedThinking = new Set(expandedThinking);
    if (expandedThinking.has(idx)) {
      expandedThinking.delete(idx);
    } else {
      expandedThinking.add(idx);
    }
  }

  // Scroll ref
  let messagesEl = $state<HTMLElement | null>(null);

  // Filtered chat-capable models + resolved active profile
  let models = $derived(modelsStore.models.filter((m) => modelMatchesAccepts(m, 'any_chat')));
  let nonChatCount = $derived(modelsStore.models.length - models.length);
  let selectedProfile = $state<ModelProfile | null>(null);
  let pleModel = $state('');
  let pleOffload = $state<'' | 'auto' | 'on' | 'off' | 'disable'>('');
  let moeTopK = $state<number | null>(null);
  let moeNormRescale = $state(false);
  let loopLayers = $state('');
  let adaptiveVerify = $state(false);
  let pld = $state(false);
  let thinkingBudget = $state<number | null>(null);
  let topLogits = $state<number | null>(null);
  let benchmark = $state(false);
  let attachedImageUrls = $state<string[]>([]);

  $effect(() => {
    const model = selectedModel.trim();
    const cached = modelProfilesStore.get(model);
    if (cached) {
      selectedProfile = cached;
      return;
    }
    if (!model || !(isLocalPath(model) || looksLikeHubId(model))) {
      selectedProfile = null;
      return;
    }
    let cancelled = false;
    void modelProfilesStore.resolve(model).then((profile) => {
      if (!cancelled && selectedModel.trim() === model) {
        selectedProfile = profile;
      }
    });
    return () => {
      cancelled = true;
    };
  });

  $effect(() => {
    const raw = imagePaths.trim();
    if (!raw) {
      attachedImageUrls = [];
      return;
    }
    const paths = raw
      .split(',')
      .map((s) => s.trim())
      .filter((p) => p.startsWith('/'));
    if (paths.length === 0) {
      attachedImageUrls = [];
      return;
    }
    let cancelled = false;
    void Promise.all(
      paths.map((p) =>
        allowAssetFile(p)
          .then(() => assetUrl(p))
          .catch((err) => {
            console.warn(`Failed to allow image asset ${p}:`, err);
            return null;
          }),
      ),
    ).then((urls) => {
      if (!cancelled) {
        attachedImageUrls = urls.filter((u): u is string => u !== null);
      }
    });
    return () => {
      cancelled = true;
    };
  });

  const showReasoningEffort = $derived(
    !selectedProfile || selectedProfile.category === 'unknown' || selectedProfile.capabilities.reasoning_effort,
  );
  const showAneControls = $derived(
    !selectedProfile ||
      selectedProfile.category === 'unknown' ||
      selectedProfile.capabilities.ane ||
      backend === 'ane',
  );
  const showMtpControls = $derived(
    !selectedProfile ||
      selectedProfile.category === 'unknown' ||
      selectedProfile.capabilities.mtp ||
      mtp,
  );
  const showMoeControls = $derived(
    !selectedProfile || selectedProfile.category === 'unknown' || selectedProfile.capabilities.moe,
  );
  const showPleControls = $derived(
    !selectedProfile || selectedProfile.category === 'unknown' || selectedProfile.capabilities.ple,
  );
  const showLoopControls = $derived(
    !selectedProfile ||
      selectedProfile.category === 'unknown' ||
      selectedProfile.capabilities.looped_depth,
  );
  const showVisionInput = $derived(
    !selectedProfile ||
      selectedProfile.category === 'unknown' ||
      selectedProfile.capabilities.chat_vision,
  );
  const showVideoInput = $derived(
    !selectedProfile ||
      selectedProfile.category === 'unknown' ||
      selectedProfile.capabilities.video_input,
  );
  const incompatibleChatModel = $derived(
    !!selectedProfile &&
      selectedProfile.category !== 'unknown' &&
      !modelMatchesAccepts(selectedProfile, 'any_chat'),
  );

  $effect(() => {
    const fallback = configStore.config?.default_model?.trim();
    if (!selectedModel && !page.url.searchParams.get('model') && fallback) {
      const cachedFallback = modelsStore.byReference(fallback);
      if (!cachedFallback || modelMatchesAccepts(cachedFallback, 'any_chat')) {
        selectedModel = fallback;
      }
    }
  });

  onMount(() => {
    const modelParam = page.url.searchParams.get('model');
    if (modelParam) {
      selectedModel = modelParam;
    } else if (!selectedModel && configStore.config?.default_model?.trim()) {
      const fallback = configStore.config.default_model.trim();
      const cachedFallback = modelsStore.byReference(fallback);
      if (!cachedFallback || modelMatchesAccepts(cachedFallback, 'any_chat')) {
        selectedModel = fallback;
      }
    }
    const loraParam = page.url.searchParams.get('lora');
    if (loraParam) {
      loraPath = loraParam;
      loraCustomPath = true;
    }

    // Load trained adapters for the dropdown
    listTrainedAdapters()
      .then((a) => {
        trainedAdapters = a;
        if (loraPath && a.some((item) => item.path === loraPath)) {
          loraCustomPath = false;
        }
      })
      .catch((err) => {
        console.warn('Failed to load trained adapters:', err);
      });
  });

  onDestroy(() => {
    // Leaving the page ends a reply nobody is reading.
    if (session) {
      void stopChat(session).catch((err) => {
        console.warn('Failed to stop chat session on destroy:', err);
      });
    }
    if (compareSessionBase) {
      void stopChat(compareSessionBase).catch((err) => {
        console.warn('Failed to stop compare chat session on destroy:', err);
      });
    }
  });

  async function scrollToBottom() {
    await tick();
    if (messagesEl) {
      messagesEl.scrollTop = messagesEl.scrollHeight;
    }
  }

  function normalizeMaxTokensValue(value: number | null | undefined): number {
    const parsed = Number(value);
    if (!Number.isFinite(parsed)) return DEFAULT_MAX_TOKENS;
    return Math.max(1, Math.floor(parsed));
  }

  function normalizeMaxTokensInput() {
    maxTokens = normalizeMaxTokensValue(maxTokens);
  }

  /** The reply being generated, if any: events of other sessions are not ours. */
  let session: string | null = null;
  let compareSessionBase: string | null = null;

  function activeToolsList(): string[] {
    const tools: string[] = [];
    if (enableWebSearch) tools.push('web_search');
    if (enablePython) tools.push('python');
    if (enableBash) tools.push('bash');
    return tools;
  }

  function buildHistoryTurns(beforeIdx?: number): ChatTurn[] {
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

  function buildInferSpec(prompt: string, loraOverride: string | undefined): InferSpec {
    return {
      model: selectedModel,
      lora: loraOverride,
      prompt,
      system: systemMessage || undefined,
      temperature: temperature ?? undefined,
      top_k: topK ?? undefined,
      top_p: topP ?? undefined,
      min_p: minP,
      max_tokens: normalizeMaxTokensValue(maxTokens),
      repetition_penalty: repetitionPenalty ?? undefined,
      frequency_penalty: frequencyPenalty,
      presence_penalty: presencePenalty,
      seed,
      fp8: fp8 || undefined,
      no_thinking: noThinking || undefined,
      hide_thinking: hideThinking || undefined,
      reasoning_effort: reasoningEffort || undefined,
      no_preserve_thinking: noPreserveThinking || undefined,
      detect_repetition: detectRepetition || undefined,
      mode: samplingMode !== 'auto' ? samplingMode : undefined,
      backend: backend !== 'auto' ? backend : undefined,
      ane_weights: aneWeights !== 'int8' ? aneWeights : undefined,
      ane_max_seq_len: aneMaxSeqLen ?? undefined,
      draft_model: draftModel.trim() || undefined,
      mtp: mtp || undefined,
      mtp_model: mtpModel.trim() || undefined,
      mtp_draft_tokens: mtpDraftTokens ?? undefined,
      experts_dir: expertsDir || undefined,
      kv_quant:
        kvQuant === 'tq4'
          ? 4
          : kvQuant === 'tq8'
            ? 8
            : kvQuant === 'auto' || kvQuant === '0' || kvQuant.startsWith('tq')
              ? undefined
              : parseInt(kvQuant),
      kv_k_bits: kvKBits ?? undefined,
      kv_v_bits: kvVBits ?? undefined,
      kv_group_size: kvGroupSize ?? undefined,
      kv_qjl: kvQjl || undefined,
      no_kv_quant: kvQuant === '0' ? true : undefined,
      kv_turboquant:
        kvQuant === 'tq4' ||
        kvQuant === 'tq8' ||
        kvQuant === 'tq2_5' ||
        kvQuant === 'tq3_5'
          ? true
          : undefined,
      kv_turboquant_preset:
        kvQuant === 'tq2_5' ? 'q2_5' : kvQuant === 'tq3_5' ? 'q3_5' : undefined,
      prefill_step_size: prefillStepSize ?? undefined,
      image: showVisionInput && imagePaths.trim()
        ? imagePaths.split(',').map((s) => s.trim()).filter(Boolean)
        : undefined,
      video: showVideoInput && videoPaths.trim()
        ? videoPaths.split(',').map((s) => s.trim()).filter(Boolean)
        : undefined,
      chat_template_kwargs: chatTemplateKwargs.trim() || undefined,
      ple_model: showPleControls && pleModel.trim() ? pleModel.trim() : undefined,
      ple_offload: showPleControls && pleOffload ? pleOffload : undefined,
      moe_top_k: showMoeControls && moeTopK != null ? moeTopK : undefined,
      moe_norm_rescale: showMoeControls && moeNormRescale ? true : undefined,
      loop_layers: showLoopControls && loopLayers.trim() ? loopLayers.trim() : undefined,
      adaptive_verify: adaptiveVerify || undefined,
      pld: pld || undefined,
      thinking_budget: thinkingBudget ?? undefined,
      top_logits: topLogits ?? undefined,
      benchmark: benchmark || undefined,
    };
  }

  function updateMsgAt(idx: number, update: (m: ChatMessage) => ChatMessage) {
    messages = messages.map((m, i) => (i === idx ? update(m) : m));
  }

  function parseToolArgs(raw: string): Record<string, unknown> {
    try {
      const parsed = JSON.parse(raw);
      return parsed && typeof parsed === 'object' && !Array.isArray(parsed)
        ? (parsed as Record<string, unknown>)
        : {};
    } catch {
      return {};
    }
  }

  async function continueAfterTools(assistantIdx: number) {
    const msg = messages[assistantIdx];
    if (!msg || isGenerating) return;
    const calls = msg.tool_calls ?? [];
    if (calls.length === 0) return;
    const statusMap = msg.toolStatus ?? {};
    if (calls.some((c) => statusMap[c.id] === 'pending' || statusMap[c.id] === 'running')) return;
    const turn = msg.agentTurn ?? 0;
    if (turn >= MAX_AGENT_TURNS) return;
    const anyExecuted = calls.some((c) => statusMap[c.id] === 'done');
    if (!anyExecuted) return;

    const history = buildHistoryTurns();
    const nextIdx = messages.length;
    messages = [...messages, { role: 'assistant', content: '', isStreaming: true, agentTurn: turn + 1 }];
    await scrollToBottom();
    await runSingleReply(history, '', nextIdx, turn + 1);
  }

  async function executeToolCall(assistantIdx: number, call: ParsedToolCall, autoContinue = true) {
    const msg = messages[assistantIdx];
    if (!msg) return;
    updateMsgAt(assistantIdx, (m) => ({
      ...m,
      toolStatus: { ...(m.toolStatus ?? {}), [call.id]: 'running' },
    }));
    let exec: ToolExecResult;
    try {
      exec = await runSandboxedTool(call.name, parseToolArgs(call.arguments));
    } catch (e) {
      exec = {
        tool: call.name,
        ok: false,
        content: `Tool execution error: ${errorMessage(e)}`,
        stdout: '',
        stderr: errorMessage(e),
        exit_code: 1,
        timed_out: false,
        duration_ms: 0,
        citations: [],
      };
    }
    updateMsgAt(assistantIdx, (m) => ({
      ...m,
      toolStatus: { ...(m.toolStatus ?? {}), [call.id]: 'done' },
      toolResults: { ...(m.toolResults ?? {}), [call.id]: exec },
    }));
    messages = [
      ...messages,
      {
        role: 'tool',
        tool_call_id: call.id,
        tool_name: call.name,
        content: exec.content,
      },
    ];
    await scrollToBottom();
    if (autoContinue) {
      await continueAfterTools(assistantIdx);
    }
  }

  async function skipToolCall(assistantIdx: number, call: ParsedToolCall) {
    updateMsgAt(assistantIdx, (m) => ({
      ...m,
      toolStatus: { ...(m.toolStatus ?? {}), [call.id]: 'skipped' },
    }));
    messages = [
      ...messages,
      {
        role: 'tool',
        tool_call_id: call.id,
        tool_name: call.name,
        content: '[Tool execution skipped by user.]',
      },
    ];
    await continueAfterTools(assistantIdx);
  }

  async function runSingleReply(
    history: ChatTurn[],
    prompt: string,
    assistantIdx: number,
    agentTurn: number,
  ) {
    isGenerating = true;
    inferenceStatus = 'loading';
    const mine = crypto.randomUUID();
    session = mine;
    compareSessionBase = null;
    let content = '';
    let thinking = '';
    const tools = activeToolsList();
    let finalized = false;

    try {
      await streamChat(
        buildInferSpec(prompt, loraPath || undefined),
        history,
        mine,
        tools,
        (ev) => {
          if (ev.type === 'token') {
            if (ev.session_id !== mine) return;
            inferenceStatus = 'generating';
            thinking += ev.thinking;
            content += ev.text;
            updateMsgAt(assistantIdx, (m) => ({ ...m, content, thinking: thinking || undefined }));
            void scrollToBottom();
          } else if (ev.type === 'done') {
            const metrics = ev.metrics;
            if (metrics.session_id !== mine) return;
            finalized = true;
            const parsed = metrics.truncated_thinking
              ? { thinking: metrics.thinking, reply: truncatedThinkingReply }
              : { thinking: metrics.thinking, reply: metrics.response_text };
            const initialStatus: Record<string, 'pending' | 'running' | 'done' | 'skipped'> = {};
            for (const call of metrics.tool_calls ?? []) {
              initialStatus[call.id] = 'pending';
            }
            updateMsgAt(assistantIdx, (m) => ({
              ...m,
              content: parsed.reply,
              thinking: parsed.thinking ?? undefined,
              isStreaming: false,
              metrics,
              tool_calls: metrics.tool_calls?.length ? metrics.tool_calls : undefined,
              toolStatus: metrics.tool_calls?.length ? initialStatus : undefined,
              agentTurn,
            }));
            session = null;
            isGenerating = false;
            inferenceStatus = 'done';
            void scrollToBottom();

            if (
              toolApprovalMode === 'auto' &&
              metrics.tool_calls?.length &&
              agentTurn < MAX_AGENT_TURNS &&
              !metrics.stopped
            ) {
              void (async () => {
                for (const call of metrics.tool_calls ?? []) {
                  await executeToolCall(assistantIdx, call, false);
                }
                await continueAfterTools(assistantIdx);
              })();
            }
          } else if (ev.type === 'error') {
            if (ev.session_id !== mine) return;
            finalized = true;
            error = ev.error;
            messages = messages.filter((m, i) => !(i === assistantIdx && m.isStreaming));
            session = null;
            isGenerating = false;
            inferenceStatus = 'idle';
          }
        },
      );
      if (!finalized) {
        updateMsgAt(assistantIdx, (m) => ({ ...m, isStreaming: false }));
        if (session === mine) session = null;
        isGenerating = false;
        inferenceStatus = 'done';
      }
    } catch (e) {
      error = errorMessage(e);
      messages = messages.filter((_, i) => i !== assistantIdx);
      session = null;
      isGenerating = false;
      inferenceStatus = 'idle';
    }
  }

  async function runCompareAbReply(history: ChatTurn[], prompt: string, assistantIdx: number) {
    isGenerating = true;
    inferenceStatus = 'loading';
    const adapterId = crypto.randomUUID();
    const baseId = crypto.randomUUID();
    session = adapterId;
    compareSessionBase = baseId;
    let adapterContent = '';
    let adapterThinking = '';
    let baseContent = '';
    let baseThinking = '';
    let adapterFinished = false;
    let baseFinished = false;

    const maybeFinishBoth = () => {
      if (adapterFinished && baseFinished) {
        session = null;
        compareSessionBase = null;
        isGenerating = false;
        inferenceStatus = 'done';
      }
    };

    try {
      await Promise.all([
        streamChat(buildInferSpec(prompt, undefined), history, baseId, null, (ev) => {
          if (ev.type === 'token' && ev.session_id === baseId) {
            inferenceStatus = 'generating';
            baseThinking += ev.thinking;
            baseContent += ev.text;
            updateMsgAt(assistantIdx, (m) => ({
              ...m,
              abBase: {
                ...(m.abBase ?? { content: '', isStreaming: true }),
                content: baseContent,
                thinking: baseThinking || undefined,
                isStreaming: true,
              },
            }));
            void scrollToBottom();
          } else if (ev.type === 'done' && ev.metrics.session_id === baseId) {
            const metrics = ev.metrics;
            baseFinished = true;
            updateMsgAt(assistantIdx, (m) => ({
              ...m,
              abBase: {
                content: metrics.truncated_thinking ? truncatedThinkingReply : metrics.response_text,
                thinking: metrics.thinking ?? undefined,
                isStreaming: false,
                metrics,
              },
            }));
            maybeFinishBoth();
          } else if (ev.type === 'error' && ev.session_id === baseId) {
            baseFinished = true;
            updateMsgAt(assistantIdx, (m) => ({
              ...m,
              abBase: {
                ...(m.abBase ?? { content: '', isStreaming: false }),
                isStreaming: false,
                error: ev.error,
              },
            }));
            maybeFinishBoth();
          }
        }),
        streamChat(buildInferSpec(prompt, loraPath || undefined), history, adapterId, null, (ev) => {
          if (ev.type === 'token' && ev.session_id === adapterId) {
            inferenceStatus = 'generating';
            adapterThinking += ev.thinking;
            adapterContent += ev.text;
            updateMsgAt(assistantIdx, (m) => ({
              ...m,
              content: adapterContent,
              thinking: adapterThinking || undefined,
            }));
            void scrollToBottom();
          } else if (ev.type === 'done' && ev.metrics.session_id === adapterId) {
            const metrics = ev.metrics;
            adapterFinished = true;
            updateMsgAt(assistantIdx, (m) => ({
              ...m,
              content: metrics.truncated_thinking ? truncatedThinkingReply : metrics.response_text,
              thinking: metrics.thinking ?? undefined,
              isStreaming: false,
              metrics,
            }));
            maybeFinishBoth();
          } else if (ev.type === 'error' && ev.session_id === adapterId) {
            adapterFinished = true;
            error = `Adapter error: ${ev.error}`;
            updateMsgAt(assistantIdx, (m) => ({ ...m, isStreaming: false }));
            maybeFinishBoth();
          }
        }),
      ]);
      if (!adapterFinished || !baseFinished) {
        adapterFinished = true;
        baseFinished = true;
        maybeFinishBoth();
      }
    } catch (e) {
      error = errorMessage(e);
      session = null;
      compareSessionBase = null;
      isGenerating = false;
      inferenceStatus = 'idle';
      updateMsgAt(assistantIdx, (m) => ({
        ...m,
        isStreaming: false,
        abBase: m.abBase ? { ...m.abBase, isStreaming: false } : undefined,
      }));
    }
  }

  async function sendPromptText(prompt: string) {
    if (!prompt.trim() || isGenerating) return;
    if (!selectedModel) {
      error = 'Choose a model first.';
      return;
    }
    if (incompatibleChatModel) {
      error = selectedProfile?.unsupported_reason ?? `${selectedProfile?.family ?? selectedModel} is not a chat/inference model.`;
      return;
    }

    error = null;
    const history = buildHistoryTurns();
    const isAb = compareAb && loraPath.trim().length > 0;
    const assistantIdx = messages.length + 1;

    messages = [
      ...messages,
      { role: 'user', content: prompt },
      {
        role: 'assistant',
        content: '',
        isStreaming: true,
        agentTurn: 0,
        abBase: isAb ? { content: '', isStreaming: true } : undefined,
      },
    ];
    await scrollToBottom();

    if (isAb) {
      await runCompareAbReply(history, prompt, assistantIdx);
    } else {
      await runSingleReply(history, prompt, assistantIdx, 0);
    }
  }

  async function handleSend() {
    if (!userInput.trim() || isGenerating) return;
    const prompt = userInput.trim();
    userInput = '';
    await sendPromptText(prompt);
  }

  async function handleStop() {
    if (session) await stopChat(session).catch(console.error);
    if (compareSessionBase) await stopChat(compareSessionBase).catch(console.error);
    // The reply stops at its next token; what was written is kept.
  }

  async function clearChat() {
    if (isGenerating) {
      await handleStop();
      session = null;
      compareSessionBase = null;
      isGenerating = false;
      inferenceStatus = 'idle';
    }
    messages = [];
    error = null;
  }

  /** Copy text to clipboard with brief visual feedback. */
  let copiedIdx = $state<number | null>(null);
  async function copyMessage(idx: number) {
    const msg = messages[idx];
    if (!msg) return;
    const text = msg.thinking ? `<think>\n${msg.thinking}\n</think>\n${msg.content}` : msg.content;
    await navigator.clipboard.writeText(text);
    copiedIdx = idx;
    setTimeout(() => { if (copiedIdx === idx) copiedIdx = null; }, 1500);
  }

  /** Delete assistant response at idx (and any trailing tool turns for it) and regenerate from preceding user message. */
  async function regenerate(idx: number) {
    if (isGenerating || idx < 1 || messages[idx]?.role !== 'assistant') return;
    let userIdx = idx - 1;
    while (userIdx >= 0 && messages[userIdx]?.role !== 'user') {
      userIdx--;
    }
    const userMsg = userIdx >= 0 ? messages[userIdx] : null;
    if (!userMsg || userMsg.role !== 'user') return;

    messages = messages.slice(0, userIdx);
    await sendPromptText(userMsg.content);
  }

  async function attachImageFile() {
    try {
      const picked = await pickFile('Attach image for vision model');
      if (!picked) return;
      const existing = imagePaths
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean);
      if (!existing.includes(picked)) {
        imagePaths = [...existing, picked].join(', ');
      }
    } catch (e) {
      error = errorMessage(e);
    }
  }

  async function attachVideoDir() {
    try {
      const picked = await pickDirectory('Select video frames directory');
      if (!picked) return;
      const existing = videoPaths
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean);
      if (!existing.includes(picked)) {
        videoPaths = [...existing, picked].join(', ');
      }
    } catch (e) {
      error = errorMessage(e);
    }
  }

  function handleKeyDown(e: KeyboardEvent) {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      handleSend();
    }
  }
</script>

<div class="flex flex-col h-full min-h-0">
  <!-- Top config bar -->
  <div class="flex-shrink-0 max-h-[45%] overflow-y-auto scrollbar-thin px-4 py-3 bg-white dark:bg-surface-800 border-b border-surface-200 dark:border-surface-700">
    <div class="flex items-center gap-3 flex-wrap">
      <!-- Model selector -->
      <div class="flex-1 min-w-[200px] max-w-[400px]">
        <label for="inf-model" class="sr-only">Select chat model</label>
        <select id="inf-model" class="input text-sm" bind:value={selectedModel}>
          <option value="">
            {!modelsStore.loaded && modelsStore.loading && models.length === 0 ? 'Scanning local models…' : 'Select a chat model...'}
          </option>
          {#each models as model (model.reference)}
            <option value={model.reference}>
              {model.id.split('/').pop()} ({model.profile?.family ?? model.model_type} · {model.size_formatted})
            </option>
          {/each}
        </select>
      </div>

      <!-- LoRA adapter -->
      <div class="flex-1 min-w-[160px] max-w-[320px]">
        <label for="inf-lora" class="sr-only">LoRA adapter</label>
        {#if trainedAdapters.length > 0 && !loraCustomPath}
          <select id="inf-lora" class="input text-sm" bind:value={loraPath} onchange={(e) => {
            const selectedValue = (e.target as HTMLSelectElement).value;
            if (selectedValue === '__custom__') { loraCustomPath = true; loraPath = ''; return; }
            // Auto-select matching base model when a LoRA adapter is chosen
            const adapter = trainedAdapters.find(a => a.path === selectedValue);
            if (adapter?.base_model) {
              const match = models.find(m => m.id === adapter.base_model || m.reference === adapter.base_model || m.id.endsWith('/' + adapter.base_model));
              if (match) selectedModel = match.reference;
            }
          }}>
            <option value="">No adapter (base model)</option>
            {#each trainedAdapters as adapter}
              <option value={adapter.path}>
                {adapter.name}{adapter.rank ? ` r=${adapter.rank}` : ''}
              </option>
            {/each}
            <option value="__custom__">Custom path...</option>
          </select>
        {:else}
          <div class="flex gap-1">
            <input
              id="inf-lora"
              type="text"
              class="input text-sm flex-1"
              placeholder="LoRA adapter path (optional)"
              bind:value={loraPath}
            />
            {#if trainedAdapters.length > 0}
              <button type="button" class="btn-ghost btn-sm text-xs" onclick={() => { loraCustomPath = false; loraPath = ''; }}>List</button>
            {/if}
          </div>
        {/if}
      </div>

      <div class="w-28">
        <label class="label text-xs" for="inf-maxtok">Max Tokens</label>
        <input
          id="inf-maxtok"
          type="number"
          class="input text-sm"
          min="1"
          step="1"
          bind:value={maxTokens}
          onblur={normalizeMaxTokensInput}
        />
      </div>

      <!-- Parameters toggle -->
      <button
        class="btn-secondary btn-sm"
        aria-label="Toggle generation parameters"
        aria-expanded={showParams}
        onclick={() => (showParams = !showParams)}
      >
        <svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24" aria-hidden="true">
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 6V4m0 2a2 2 0 100 4m0-4a2 2 0 110 4m-6 8a2 2 0 100-4m0 4a2 2 0 110-4m0 4v2m0-6V4m6 6v10m6-2a2 2 0 100-4m0 4a2 2 0 110-4m0 4v2m0-6V4" />
        </svg>
        Params
      </button>

      <label class="flex items-center gap-2 text-sm cursor-pointer">
        <input type="checkbox" class="rounded" bind:checked={showThinking} />
        <span class="text-surface-600 dark:text-surface-400">Show thinking</span>
      </label>

      {#if loraPath.trim()}
        <label class="flex items-center gap-2 text-sm cursor-pointer" title="Stream Base model and Fine-tuned Adapter side by side">
          <input type="checkbox" class="rounded" bind:checked={compareAb} />
          <span class="text-surface-600 dark:text-surface-400">Compare A/B</span>
        </label>
      {/if}

      <div class="flex items-center gap-2 rounded-lg border border-surface-200 dark:border-surface-700 px-2.5 py-1 text-xs">
        <span class="font-medium text-surface-500 uppercase tracking-wide">Tools</span>
        <label class="flex items-center gap-1 cursor-pointer">
          <input type="checkbox" class="rounded" bind:checked={enableWebSearch} disabled={compareAb && loraPath.trim().length > 0} />
          <span>Web Search</span>
        </label>
        <label class="flex items-center gap-1 cursor-pointer">
          <input type="checkbox" class="rounded" bind:checked={enablePython} disabled={compareAb && loraPath.trim().length > 0} />
          <span>Python</span>
        </label>
        <label class="flex items-center gap-1 cursor-pointer">
          <input type="checkbox" class="rounded" bind:checked={enableBash} disabled={compareAb && loraPath.trim().length > 0} />
          <span>Bash</span>
        </label>
        {#if enableWebSearch || enablePython || enableBash}
          <select class="bg-transparent text-xs font-medium text-surface-700 dark:text-surface-300 outline-none" aria-label="Tool approval mode" bind:value={toolApprovalMode}>
            <option value="ask">Ask</option>
            <option value="auto">Auto</option>
          </select>
        {/if}
      </div>

      {#if autoTuneBadge}
        <span class="hidden lg:inline-flex items-center gap-1 rounded-full bg-accent-500/10 px-2.5 py-0.5 text-xs font-medium text-accent-700 dark:text-accent-300" title="Automatic model-card & quantization-aware sampling parameters">
          {resolvedDefaults?.auto_tuned ? 'Auto-tuned:' : 'Defaults:'} {autoTuneBadge}
        </span>
      {/if}

      <button
        class="btn-ghost btn-sm text-surface-500"
        aria-label="Clear conversation"
        onclick={clearChat}
      >
        <svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24" aria-hidden="true">
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16" />
        </svg>
      </button>
    </div>

    <!-- Generation params collapsible -->
    {#if showParams}
      <div class="mt-3 pt-3 border-t border-surface-200 dark:border-surface-700 space-y-3">
        <!-- Row 1: core sampling -->
        <div class="grid grid-cols-2 md:grid-cols-4 gap-4">
          <div>
            <label class="label" for="inf-temp">Temperature</label>
            <input id="inf-temp" type="number" class="input text-sm" step="0.05" min="0" max="2" placeholder={autoPh(resolvedDefaults?.temperature)} bind:value={temperature} />
          </div>
          <div>
            <label class="label" for="inf-topk">Top-K</label>
            <input id="inf-topk" type="number" class="input text-sm" min="0" placeholder={autoPh(resolvedDefaults?.top_k)} bind:value={topK} />
          </div>
          <div>
            <label class="label" for="inf-topp">Top-P</label>
            <input id="inf-topp" type="number" class="input text-sm" step="0.05" min="0" max="1" placeholder={autoPh(resolvedDefaults?.top_p)} bind:value={topP} />
          </div>
          <div>
            <label class="label" for="inf-minp">Min-P</label>
            <input id="inf-minp" type="number" class="input text-sm" step="0.01" min="0" max="1" placeholder={autoPh(resolvedDefaults?.min_p, 'Auto (off)')} bind:value={minP} />
          </div>
        </div>
        <!-- Row 2: penalties, seed, KV cache -->
        <div class="grid grid-cols-2 md:grid-cols-5 gap-4">
          <div>
            <label class="label" for="inf-rep">Rep. Penalty</label>
            <input id="inf-rep" type="number" class="input text-sm" step="0.05" min="1" placeholder={autoPh(resolvedDefaults?.repetition_penalty, 'Auto (1.0)')} bind:value={repetitionPenalty} />
          </div>
          <div>
            <label class="label" for="inf-freq">Freq. Penalty</label>
            <input id="inf-freq" type="number" class="input text-sm" step="0.05" min="0" max="2" placeholder={autoPh(resolvedDefaults?.frequency_penalty, 'Auto (0.0)')} bind:value={frequencyPenalty} />
          </div>
          <div>
            <label class="label" for="inf-pres">Pres. Penalty</label>
            <input id="inf-pres" type="number" class="input text-sm" step="0.05" min="0" max="2" placeholder={autoPh(resolvedDefaults?.presence_penalty, 'Auto (0.0)')} bind:value={presencePenalty} />
          </div>
          <div>
            <label class="label" for="inf-seed">Seed</label>
            <input id="inf-seed" type="number" class="input text-sm" min="0" placeholder="Random" bind:value={seed} />
          </div>
          <div>
            <label class="label" for="inf-kvq">KV Cache</label>
            <select id="inf-kvq" class="input text-sm" bind:value={kvQuant}>
              <option value="auto">Auto</option>
              <option value="0">FP16</option>
              <option value="8">Q8</option>
              <option value="4">Q4</option>
              <option value="tq4">TurboQ4</option>
              <option value="tq8">TurboQ8</option>
              <option value="tq2_5">TurboQ2.5</option>
              <option value="tq3_5">TurboQ3.5</option>
            </select>
          </div>
        </div>
        <!-- Row 3: backend, sampling mode, thinking & repetition -->
        <div class="grid grid-cols-2 md:grid-cols-5 gap-4 items-end">
          <div>
            <label class="label" for="inf-backend">Backend</label>
            <select id="inf-backend" class="input text-sm" bind:value={backend}>
              <option value="auto">Auto</option>
              <option value="standard">GPU (MLX/Metal)</option>
              {#if showAneControls}
                <option value="ane">ANE (Neural Engine)</option>
              {/if}
            </select>
          </div>
          {#if showAneControls}
            <div>
              <label class="label" for="inf-ane-weights">ANE Weights</label>
              <select id="inf-ane-weights" class="input text-sm" bind:value={aneWeights}>
                <option value="int8">INT8 (default)</option>
                <option value="fp16">FP16</option>
                <option value="lut6">LUT6</option>
                <option value="lut4">LUT4</option>
              </select>
            </div>
            <div>
              <label class="label" for="inf-ane-ctx">ANE Max Context</label>
              <input id="inf-ane-ctx" type="number" class="input text-sm" min="128" placeholder="4096" bind:value={aneMaxSeqLen} />
            </div>
          {/if}
          <div>
            <label class="label" for="inf-mode">Sampling Mode</label>
            <select id="inf-mode" class="input text-sm" bind:value={samplingMode}>
              <option value="auto">Auto</option>
              <option value="thinking-general">Thinking General</option>
              <option value="thinking-coding">Thinking Coding</option>
              <option value="instruct-general">Instruct General</option>
              <option value="instruct-reasoning">Instruct Reasoning</option>
            </select>
          </div>
          {#if showReasoningEffort}
            <div>
              <label class="label" for="inf-effort">Reasoning Effort</label>
              <select id="inf-effort" class="input text-sm" bind:value={reasoningEffort} title="For models with a reasoning_effort control: xhigh, medium, low (Qwen3.8); low, medium, high (gpt-oss)">
                <option value="">Model default</option>
                <option value="low">Low</option>
                <option value="medium">Medium</option>
                <option value="high">High</option>
                <option value="xhigh">XHigh</option>
              </select>
            </div>
          {/if}
          <div>
            <label class="label" for="inf-think-budget">Thinking Budget</label>
            <input id="inf-think-budget" type="number" class="input text-sm" min="0" placeholder="Unlimited" bind:value={thinkingBudget} />
          </div>
        </div>
        <!-- Row 4: toggles -->
        <div class="flex flex-wrap gap-x-5 gap-y-2 text-sm">
          <label class="flex items-center gap-2 cursor-pointer">
            <input type="checkbox" class="rounded" bind:checked={fp8} />
            <span class="text-surface-600 dark:text-surface-400">FP8 weights</span>
          </label>
          <label class="flex items-center gap-2 cursor-pointer">
            <input type="checkbox" class="rounded" bind:checked={noThinking} />
            <span class="text-surface-600 dark:text-surface-400">Disable thinking</span>
          </label>
          <label class="flex items-center gap-2 cursor-pointer">
            <input type="checkbox" class="rounded" bind:checked={hideThinking} />
            <span class="text-surface-600 dark:text-surface-400">Hide thinking</span>
          </label>
          <label class="flex items-center gap-2 cursor-pointer" title="Keep only the current turn's thinking in the prompt (models with preserve_thinking, e.g. Qwen3.8)">
            <input type="checkbox" class="rounded" bind:checked={noPreserveThinking} />
            <span class="text-surface-600 dark:text-surface-400">Drop earlier thinking</span>
          </label>
          <label class="flex items-center gap-2 cursor-pointer">
            <input type="checkbox" class="rounded" bind:checked={detectRepetition} />
            <span class="text-surface-600 dark:text-surface-400">Detect repetition</span>
          </label>
          <label class="flex items-center gap-2 cursor-pointer">
            <input type="checkbox" class="rounded" bind:checked={kvQjl} />
            <span class="text-surface-600 dark:text-surface-400">KV QJL</span>
          </label>
          {#if showMtpControls}
            <label class="flex items-center gap-2 cursor-pointer">
              <input type="checkbox" class="rounded" bind:checked={mtp} />
              <span class="text-surface-600 dark:text-surface-400">Qwen MTP</span>
            </label>
          {/if}
          <label class="flex items-center gap-2 cursor-pointer">
            <input type="checkbox" class="rounded" bind:checked={adaptiveVerify} />
            <span class="text-surface-600 dark:text-surface-400">Adaptive Verify</span>
          </label>
          <label class="flex items-center gap-2 cursor-pointer">
            <input type="checkbox" class="rounded" bind:checked={pld} />
            <span class="text-surface-600 dark:text-surface-400">Prompt Lookup (PLD)</span>
          </label>
          <label class="flex items-center gap-2 cursor-pointer">
            <input type="checkbox" class="rounded" bind:checked={benchmark} />
            <span class="text-surface-600 dark:text-surface-400">Benchmark Stats</span>
          </label>
        </div>
        <!-- Row 5: speculative decoding, KV fine-tuning & model-specific extensions -->
        <details class="rounded-lg border border-surface-200 dark:border-surface-700">
          <summary class="cursor-pointer select-none px-3 py-1.5 text-xs font-semibold text-surface-600 dark:text-surface-300">
            Advanced (Speculative, KV K/V bits, Model Hardware, Template Kwargs)
          </summary>
          <div class="p-3 space-y-3">
            <div class="grid grid-cols-2 md:grid-cols-5 gap-3">
              <div>
                <label class="label" for="inf-kv-k">KV K Bits</label>
                <input id="inf-kv-k" type="number" class="input text-sm" min="2" max="8" placeholder="Auto" bind:value={kvKBits} />
              </div>
              <div>
                <label class="label" for="inf-kv-v">KV V Bits</label>
                <input id="inf-kv-v" type="number" class="input text-sm" min="2" max="8" placeholder="Auto" bind:value={kvVBits} />
              </div>
              <div>
                <label class="label" for="inf-kv-grp">KV Group Size</label>
                <input id="inf-kv-grp" type="number" class="input text-sm" min="16" placeholder="64" bind:value={kvGroupSize} />
              </div>
              <div>
                <label class="label" for="inf-prefill">Prefill Step Size</label>
                <input id="inf-prefill" type="number" class="input text-sm" min="1" placeholder="2048" bind:value={prefillStepSize} />
              </div>
              <div>
                <label class="label" for="inf-top-logits">Top Logits</label>
                <input id="inf-top-logits" type="number" class="input text-sm" min="0" placeholder="Off" bind:value={topLogits} />
              </div>
            </div>
            <div class="grid grid-cols-1 md:grid-cols-3 gap-3">
              <div>
                <label class="label" for="inf-draft">Draft Model</label>
                <input id="inf-draft" type="text" class="input text-sm" placeholder="HF id or path (optional)" bind:value={draftModel} />
              </div>
              {#if showMtpControls}
                <div>
                  <label class="label" for="inf-mtp-model">MTP Checkpoint</label>
                  <input id="inf-mtp-model" type="text" class="input text-sm" placeholder="Bundled mtp.* by default" bind:value={mtpModel} />
                </div>
                <div>
                  <label class="label" for="inf-mtp-tokens">MTP Draft Tokens</label>
                  <input id="inf-mtp-tokens" type="number" class="input text-sm" min="1" max="16" placeholder="3" bind:value={mtpDraftTokens} />
                </div>
              {/if}
              {#if showLoopControls}
                <div>
                  <label class="label" for="inf-loop-layers">Loop Layers</label>
                  <input id="inf-loop-layers" type="text" class="input text-sm" placeholder="auto, off, or layers" bind:value={loopLayers} />
                </div>
              {/if}
            </div>
            {#if showVisionInput || showVideoInput}
              <div class="grid grid-cols-1 md:grid-cols-2 gap-3">
                {#if showVisionInput}
                  <div>
                    <label class="label" for="inf-images">Image Paths (csv)</label>
                    <div class="flex gap-1.5">
                      <input id="inf-images" type="text" class="input text-sm flex-1" placeholder="/path/img1.png, /path/img2.png" bind:value={imagePaths} />
                      <button type="button" class="btn-secondary btn-sm shrink-0" onclick={attachImageFile}>File</button>
                    </div>
                  </div>
                {/if}
                {#if showVideoInput}
                  <div>
                    <label class="label" for="inf-videos">Video Frame Dirs (csv)</label>
                    <div class="flex gap-1.5">
                      <input id="inf-videos" type="text" class="input text-sm flex-1" placeholder="/path/frames_dir" bind:value={videoPaths} />
                      <button type="button" class="btn-secondary btn-sm shrink-0" onclick={attachVideoDir}>Folder</button>
                    </div>
                  </div>
                {/if}
              </div>
            {/if}
            {#if showMoeControls}
              <div class="grid grid-cols-1 md:grid-cols-3 gap-3 items-end">
                <div>
                  <label class="label" for="inf-experts">Packed Experts Dir</label>
                  <input id="inf-experts" type="text" class="input text-sm" placeholder="Path to packed experts (optional)" bind:value={expertsDir} />
                </div>
                <div>
                  <label class="label" for="inf-moe-topk">MoE Top-K</label>
                  <input id="inf-moe-topk" type="number" class="input text-sm" min="1" max="32" placeholder="Model default" bind:value={moeTopK} />
                </div>
                <label class="flex items-center gap-2 text-sm pb-2 cursor-pointer">
                  <input type="checkbox" class="rounded" bind:checked={moeNormRescale} />
                  <span class="text-surface-600 dark:text-surface-400">MoE Norm Rescale</span>
                </label>
              </div>
            {/if}
            {#if showPleControls}
              <div class="grid grid-cols-1 md:grid-cols-2 gap-3 items-end">
                <div>
                  <label class="label" for="inf-ple-model">PLE Donor Model</label>
                  <input id="inf-ple-model" type="text" class="input text-sm" placeholder="Optional PLE donor model" bind:value={pleModel} />
                </div>
                <div>
                  <label class="label" for="inf-ple-offload">PLE Disk Offload</label>
                  <select id="inf-ple-offload" class="input text-sm" bind:value={pleOffload}>
                    <option value="">Default</option>
                    <option value="auto">Auto</option>
                    <option value="on">On</option>
                    <option value="off">Off</option>
                    <option value="disable">Disable</option>
                  </select>
                </div>
              </div>
            {/if}
            <div>
              <label class="label" for="inf-kwargs">Chat Template Kwargs (JSON)</label>
              <input id="inf-kwargs" type="text" class="input text-sm" placeholder='&#123;"enable_thinking": true&#125;' bind:value={chatTemplateKwargs} />
            </div>
          </div>
        </details>
      </div>
    {/if}
  </div>

  <!-- System message -->
  <div class="flex-shrink-0 px-4 py-2 bg-surface-50 dark:bg-surface-900/50 border-b border-surface-200 dark:border-surface-700">
    <div class="flex items-center gap-2">
      <label for="inf-system" class="text-xs font-medium text-surface-500 uppercase tracking-wider whitespace-nowrap">System:</label>
      <input
        id="inf-system"
        type="text"
        class="flex-1 text-sm bg-transparent border-none outline-none text-surface-700 dark:text-surface-300 placeholder-surface-400"
        placeholder="System message..."
        bind:value={systemMessage}
      />
    </div>
  </div>

  <!-- Messages area -->
  <div
    class="flex-1 overflow-y-auto scrollbar-thin px-6 py-4 space-y-4 w-full max-w-5xl mx-auto"
    bind:this={messagesEl}
    aria-label="Conversation"
    aria-live="polite"
    style="min-height: 0;"
  >
    {#if messages.length === 0}
      <div class="grid place-items-center min-h-full text-center">
        <div>
          <h1 class="text-2xl mb-2">{selectedModel ? 'New conversation' : 'Chat with a local model'}</h1>
          {#if modelsStore.loaded && !models.length}
            <p class="text-sm text-surface-500 mb-4">Add a compatible language model to start chatting.</p>
            <a href="/models" class="btn-primary">Browse models</a>
          {:else if !selectedModel}
            <p class="text-sm text-surface-500">Choose a model above to get started.</p>
          {:else}
            <p class="text-sm text-surface-500 mb-4 break-all">{selectedModel.split('/').pop()}</p>
            <div class="flex flex-wrap gap-2 justify-center">
              {#each ['Explain a concept', 'Review code', 'Summarize text'] as topic}
                <button class="btn-secondary btn-sm" onclick={() => {
                  userInput = topic + '\n' + userInput;
                  document.getElementById('inf-input')?.focus();
                }}>{topic}</button>
              {/each}
            </div>
          {/if}
        </div>
      </div>
    {:else if selectedModel}
      <!-- Config badge: shows what model+adapter combo is active -->
      <div class="flex justify-center mb-2">
        <span class="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-surface-100 dark:bg-surface-800 border border-surface-200 dark:border-surface-700 text-xs text-surface-500 dark:text-surface-400">
          <svg class="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24" aria-hidden="true"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 3v2m6-2v2M9 19v2m6-2v2M5 9H3m2 6H3m18-6h-2m2 6h-2M7 19h10a2 2 0 002-2V7a2 2 0 00-2-2H7a2 2 0 00-2 2v10a2 2 0 002 2z" /></svg>
          {configLabel}
        </span>
      </div>
    {/if}

    {#each messages as message, idx}
      {#if message.role === 'user'}
        <!-- User message -->
        <div class="group flex justify-end gap-1 items-end" role="article" aria-label="User message">
          <button
            class="opacity-0 group-hover:opacity-100 transition-opacity p-1 rounded text-surface-400 hover:text-surface-600 dark:hover:text-surface-300"
            aria-label="Copy message"
            onclick={() => copyMessage(idx)}
          >
            {#if copiedIdx === idx}
              <svg class="w-3.5 h-3.5 text-green-500" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M5 13l4 4L19 7" /></svg>
            {:else}
              <svg class="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M8 16H6a2 2 0 01-2-2V6a2 2 0 012-2h8a2 2 0 012 2v2m-6 12h8a2 2 0 002-2v-8a2 2 0 00-2-2h-8a2 2 0 00-2 2v8a2 2 0 002 2z" /></svg>
            {/if}
          </button>
          <div class="max-w-[70%] bg-primary-600 text-white rounded-2xl rounded-tr-sm px-4 py-3 text-sm leading-relaxed whitespace-pre-wrap">
            {message.content}
          </div>
        </div>
      {:else if message.role === 'tool'}
        <!-- Tool output turn -->
        <div class="flex justify-start" role="article" aria-label="Tool result">
          <details class="max-w-[80%] rounded-lg border border-surface-200 dark:border-surface-700 bg-surface-50 dark:bg-surface-900/60 px-3 py-2 text-xs">
            <summary class="cursor-pointer select-none font-mono font-medium text-surface-600 dark:text-surface-300">
              Tool result: {message.tool_name ?? 'tool'} ({message.content.length} chars)
            </summary>
            <pre class="mt-2 max-h-60 overflow-auto whitespace-pre-wrap font-mono text-[11px] text-surface-700 dark:text-surface-300">{message.content}</pre>
          </details>
        </div>
      {:else if message.abBase}
        <!-- Base vs. Adapter Side-by-Side A/B Card -->
        <div class="grid grid-cols-1 md:grid-cols-2 gap-3" role="article" aria-label="Base vs Adapter comparison">
          <div class="rounded-2xl bg-white dark:bg-surface-800 border border-surface-200 dark:border-surface-700 p-4 space-y-2">
            <div class="flex items-center justify-between text-xs font-semibold text-surface-500 uppercase tracking-wider">
              <span>Base Model</span>
              {#if message.abBase.metrics?.tok_per_sec != null}
                <span class="font-mono">{message.abBase.metrics.tok_per_sec.toFixed(1)} tok/s · {message.abBase.metrics.ttft_ms?.toFixed(0) ?? '-'}ms TTFT</span>
              {/if}
            </div>
            {#if message.abBase.error}
              <p class="text-xs text-red-600 dark:text-red-400">{message.abBase.error}</p>
            {:else}
              <div class="text-sm leading-relaxed text-surface-900 dark:text-surface-100 markdown-content">
                {#if message.abBase.content}{@html renderMarkdown(message.abBase.content)}{/if}
                {#if message.abBase.isStreaming}
                  <span class="inline-block w-2 h-4 bg-surface-400 animate-pulse ml-0.5 align-text-bottom"></span>
                {/if}
              </div>
            {/if}
          </div>
          <div class="rounded-2xl bg-white dark:bg-surface-800 border border-accent-500/40 p-4 space-y-2">
            <div class="flex items-center justify-between text-xs font-semibold text-accent-600 dark:text-accent-400 uppercase tracking-wider">
              <span>Adapter ({configLabel})</span>
              {#if message.metrics?.tok_per_sec != null}
                <span class="font-mono">{message.metrics.tok_per_sec.toFixed(1)} tok/s · {message.metrics.ttft_ms?.toFixed(0) ?? '-'}ms TTFT</span>
              {/if}
            </div>
            <div class="text-sm leading-relaxed text-surface-900 dark:text-surface-100 markdown-content">
              {#if message.content}{@html renderMarkdown(message.content)}{/if}
              {#if message.isStreaming}
                <span class="inline-block w-2 h-4 bg-primary-500 animate-pulse ml-0.5 align-text-bottom"></span>
              {/if}
            </div>
          </div>
        </div>
      {:else}
        <!-- Assistant message -->
        <div class="group flex justify-start gap-1 items-end" role="article" aria-label="Assistant message">
          <div class="max-w-[80%] space-y-2">
            <!-- Thinking block (collapsible, global showThinking filter) -->
            {#if message.thinking && showThinking}
              <div class="border border-surface-200 dark:border-surface-700 rounded-lg overflow-hidden">
                <button
                  class="w-full flex items-center justify-between px-3 py-2 text-xs text-surface-500 dark:text-surface-400 hover:bg-surface-100 dark:hover:bg-surface-800 transition-colors"
                  aria-expanded={expandedThinking.has(idx)}
                  onclick={() => toggleThinking(idx)}
                >
                  <span class="flex items-center gap-1.5">
                    <svg class="w-3 h-3 text-surface-400" fill="none" stroke="currentColor" viewBox="0 0 24 24" aria-hidden="true">
                      <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9.663 17h4.673M12 3v1m6.364 1.636l-.707.707M21 12h-1M4 12H3m3.343-5.657l-.707-.707m2.828 9.9a5 5 0 117.072 0l-.548.547A3.374 3.374 0 0014 18.469V19a2 2 0 11-4 0v-.531c0-.895-.356-1.754-.988-2.386l-.548-.547z" />
                    </svg>
                    <span class="font-medium uppercase tracking-wider">Thinking</span>
                    <span class="text-surface-400 dark:text-surface-500">({message.thinking.length} chars)</span>
                  </span>
                  <span class="text-surface-400 dark:text-surface-500">
                    {expandedThinking.has(idx) ? '▼' : '▶'}
                  </span>
                </button>
                {#if expandedThinking.has(idx) || (message.isStreaming && !message.content)}
                  <div class="px-3 py-2 text-xs text-surface-600 dark:text-surface-400 font-mono whitespace-pre-wrap leading-relaxed border-t border-surface-200 dark:border-surface-700 max-h-96 overflow-y-auto bg-surface-50 dark:bg-surface-900/50">
                    {message.thinking}
                  </div>
                {/if}
              </div>
            {/if}

            <!-- Response with markdown rendering -->
            {#if message.content || message.isStreaming || !message.tool_calls?.length}
              <div class="rounded-2xl rounded-tl-sm bg-white dark:bg-surface-800 border border-surface-200 dark:border-surface-700 px-4 py-3 text-sm leading-relaxed text-surface-900 dark:text-surface-100 markdown-content">
                {#if message.content}
                  {@html renderMarkdown(message.content)}
                {/if}
                {#if message.isStreaming}
                  <span class="inline-block w-2 h-4 bg-primary-500 animate-pulse ml-0.5 align-text-bottom" aria-label="Generating..." aria-live="polite"></span>
                {/if}
              </div>
            {/if}
            <!-- Inline sandboxed tool-call cards -->
            {#if message.tool_calls?.length}
              <div class="space-y-2">
                {#each message.tool_calls as call (call.id)}
                  {const status = $derived(message.toolStatus?.[call.id] ?? 'pending')}
                  {const result = $derived(message.toolResults?.[call.id])}
                  <div class="rounded-xl border border-surface-200 dark:border-surface-700 bg-surface-50 dark:bg-surface-900/60 p-3 text-xs space-y-2">
                    <div class="flex items-center justify-between gap-3">
                      <span class="font-mono font-semibold text-surface-800 dark:text-surface-200">
                        {call.name === 'python' ? 'Python (Seatbelt)' : call.name === 'bash' ? 'Bash (Seatbelt)' : 'Web Search'}
                      </span>
                      {#if status === 'pending'}
                        <div class="flex items-center gap-2">
                          <button class="btn-primary btn-sm text-xs" disabled={isGenerating} onclick={() => executeToolCall(idx, call)}>Run (Sandboxed)</button>
                          <button class="btn-ghost btn-sm text-xs" disabled={isGenerating} onclick={() => skipToolCall(idx, call)}>Skip</button>
                        </div>
                      {:else}
                        <span class="font-mono uppercase text-[10px] text-surface-500">{status}</span>
                      {/if}
                    </div>
                    <pre class="overflow-x-auto rounded bg-surface-100 dark:bg-surface-800 p-2 font-mono text-[11px] text-surface-700 dark:text-surface-300">{call.arguments}</pre>
                    {#if result?.citations.length}
                      <ul class="space-y-1 text-[11px]">
                        {#each result.citations as cite}
                          <li class="truncate text-surface-600 dark:text-surface-400">
                            <span class="font-medium text-surface-800 dark:text-surface-200">{cite.title}</span>
                            — {#if /^https?:\/\//.test(cite.url)}<a href={cite.url} target="_blank" rel="noopener noreferrer" class="underline hover:text-accent-600">{cite.url}</a>{:else}{cite.url}{/if}
                          </li>
                        {/each}
                      </ul>
                    {/if}
                  </div>
                {/each}
              </div>
            {/if}
            <!-- Inference metrics -->
            {#if message.metrics && !message.isStreaming}
              <div class="flex items-center gap-3 px-2 text-[10px] text-surface-400 dark:text-surface-500 font-mono">
                {#if message.metrics.tok_per_sec != null}
                  <span>{message.metrics.tok_per_sec.toFixed(1)} tok/s</span>
                {/if}
                {#if message.metrics.ttft_ms != null}
                  <span>TTFT {message.metrics.ttft_ms.toFixed(0)}ms</span>
                {/if}
                {#if message.metrics.generated_tokens > 0}
                  <span>{message.metrics.generated_tokens} tokens</span>
                  <span>{(message.metrics.total_ms / 1000).toFixed(1)}s</span>
                {/if}
                {#if message.metrics.stopped}
                  <span>stopped</span>
                {/if}
              </div>
            {/if}
          </div>
          <!-- Action buttons: copy + regenerate (hover reveal) -->
          {#if !message.isStreaming}
            <div class="flex flex-col gap-0.5 opacity-0 group-hover:opacity-100 transition-opacity">
              <button
                class="p-1 rounded text-surface-400 hover:text-surface-600 dark:hover:text-surface-300"
                aria-label="Copy response"
                onclick={() => copyMessage(idx)}
              >
                {#if copiedIdx === idx}
                  <svg class="w-3.5 h-3.5 text-green-500" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M5 13l4 4L19 7" /></svg>
                {:else}
                  <svg class="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M8 16H6a2 2 0 01-2-2V6a2 2 0 012-2h8a2 2 0 012 2v2m-6 12h8a2 2 0 002-2v-8a2 2 0 00-2-2h-8a2 2 0 00-2 2v8a2 2 0 002 2z" /></svg>
                {/if}
              </button>
              <button
                class="p-1 rounded text-surface-400 hover:text-surface-600 dark:hover:text-surface-300"
                aria-label="Regenerate response"
                disabled={isGenerating}
                onclick={() => regenerate(idx)}
              >
                <svg class="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15" /></svg>
              </button>
            </div>
          {/if}
        </div>
      {/if}
    {/each}
  </div>

  <!-- Error -->
  {#if error}
    <div class="flex-shrink-0 mx-4 mb-2 p-3 rounded-lg bg-red-50 dark:bg-red-900/20 border border-red-200 dark:border-red-800 text-red-700 dark:text-red-300 text-sm" role="alert">
      {error}
    </div>
  {/if}

  <!-- Input area -->
  <div class="flex-shrink-0 p-4 bg-white dark:bg-surface-800 border-t border-surface-200 dark:border-surface-700">
    <!-- Status / model compatibility bar -->
    {#if incompatibleChatModel}
      <div class="mb-2 rounded-lg border border-amber-300 bg-amber-50 p-2.5 text-xs text-amber-900 dark:border-amber-700 dark:bg-amber-950/40 dark:text-amber-200" role="alert">
        {selectedProfile?.unsupported_reason ?? `${selectedProfile?.family ?? 'Selected model'} (${selectedProfile?.category}) is not a chat model.`}
      </div>
    {:else if nonChatCount > 0 && messages.length === 0}
      <p class="mb-2 text-[11px] text-surface-500">
        Showing {models.length} chat-compatible local model(s). {nonChatCount} specialized model(s) open in
        <a href="/run/speak" class="underline">Speak</a>,
        <a href="/run/transcribe" class="underline">Transcribe</a>,
        <a href="/run/image" class="underline">Image</a>, or
        <a href="/run/video" class="underline">Video</a>.
      </p>
    {/if}
    {#if attachedImageUrls.length > 0 && showVisionInput}
      <div class="mb-2 flex flex-wrap items-center gap-2">
        {#each attachedImageUrls as url, i}
          <img src={url} alt={`Attached image ${i + 1}`} class="h-14 w-14 rounded-lg border border-surface-200 dark:border-surface-700 object-cover" />
        {/each}
        <button type="button" class="btn-ghost btn-sm text-xs" onclick={() => (imagePaths = '')}>Clear images</button>
      </div>
    {/if}
    {#if inferenceStatus === 'loading'}
      <div class="flex items-center gap-2 mb-2 text-xs text-surface-400 dark:text-surface-500">
        <span class="inline-block w-3 h-3 rounded-full border-2 border-primary-400 border-t-transparent animate-spin" aria-hidden="true"></span>
        <span>Loading model...</span>
      </div>
    {:else if inferenceStatus === 'generating'}
      <div class="flex items-center gap-2 mb-2 text-xs text-primary-500 dark:text-primary-400">
        <span class="inline-block w-2 h-2 rounded-full bg-primary-500 animate-pulse" aria-hidden="true"></span>
        <span>Generating...</span>
      </div>
    {/if}
    <div class="flex gap-2 items-end">
      {#if selectedProfile?.capabilities.chat_vision}
        <button
          type="button"
          class="btn-secondary shrink-0"
          title="Attach image for vision chat"
          onclick={attachImageFile}
          disabled={isGenerating}
        >
          + Image
        </button>
      {/if}
      <label for="inf-input" class="sr-only">Type a message</label>
      <textarea
        id="inf-input"
        class="input flex-1 resize-none min-h-[44px] max-h-[120px]"
        placeholder="Message · Enter to send, Shift+Enter for a new line"
        rows="1"
        bind:value={userInput}
        onkeydown={handleKeyDown}
        disabled={isGenerating}
      ></textarea>

      {#if isGenerating}
        <button class="btn-danger" aria-label="Stop generation" onclick={handleStop}>
          <svg class="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24" aria-hidden="true">
            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 10a1 1 0 011-1h4a1 1 0 011 1v4a1 1 0 01-1 1h-4a1 1 0 01-1-1v-4z" />
          </svg>
        </button>
      {:else}
        <button
          class="btn-primary"
          aria-label="Send message"
          onclick={handleSend}
          disabled={!userInput.trim() || !selectedModel}
        >
          <svg class="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24" aria-hidden="true">
            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 19l9 2-9-18-9 18 9-2zm0 0v-8" />
          </svg>
        </button>
      {/if}
    </div>
  </div>
</div>
