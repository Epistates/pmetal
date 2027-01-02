<script lang="ts">
  import { tick } from 'svelte';
  import { page } from '$app/state';
  import { onMount, onDestroy } from 'svelte';
  import { configStore, modelProfilesStore, modelsStore } from '#lib/stores.svelte.js';
  import {
    allowAssetFile,
    assetUrl,
    errorMessage,
    getModelDefaults,
    listTrainedAdapters,
    pickDirectory,
    pickFile,
    runSandboxedTool,
    stopChat,
    streamChat,
    type ChatTurn,
    type ModelDefaults,
    type ModelProfile,
    type ParsedToolCall,
    type ToolExecResult,
    type TrainedAdapter,
  } from '#lib/api.js';
  import {
    DEFAULT_MAX_TOKENS,
    MAX_AGENT_TURNS,
    TRUNCATED_THINKING_REPLY,
    buildHistoryTurns,
    buildInferSpec,
    defaultChatParams,
    normalizeMaxTokensValue,
    parseToolArgs,
    visibilityForProfile,
    type ChatMessage,
  } from '#lib/chat.js';
  import { isLocalPath, looksLikeHubId, modelMatchesAccepts } from '#lib/forms.js';
  import { toastStore } from '#lib/toast.svelte.js';
  import ChatHeaderBar from '#lib/components/chat/ChatHeaderBar.svelte';
  import ChatParamsPanel from '#lib/components/chat/ChatParamsPanel.svelte';
  import ChatMessageList from '#lib/components/chat/ChatMessageList.svelte';
  import ChatComposer from '#lib/components/chat/ChatComposer.svelte';

  let selectedModel = $state('');
  let loraPath = $state('');
  let trainedAdapters = $state<TrainedAdapter[]>([]);
  let loraCustomPath = $state(false);
  let systemMessage = $state('You are a helpful assistant.');
  let params = $state(defaultChatParams());

  let enableWebSearch = $state(false);
  let enablePython = $state(false);
  let enableBash = $state(false);
  let toolApprovalMode = $state<'ask' | 'auto'>('ask');
  let compareAb = $state(false);
  let showParams = $state(false);
  let showThinking = $state(true);
  let expandedThinking = $state(new Set<number>());

  let defaultsSource = $state('');
  let resolvedDefaults = $state<ModelDefaults | null>(null);
  let selectedProfile = $state<ModelProfile | null>(null);
  let attachedImageUrls = $state<string[]>([]);

  let messages = $state<ChatMessage[]>([]);
  let userInput = $state('');
  let isGenerating = $state(false);
  let inferenceStatus = $state<'idle' | 'loading' | 'generating' | 'done'>('idle');
  let error = $state<string | null>(null);
  let copiedIdx = $state<number | null>(null);
  let messagesEl = $state<HTMLElement | null>(null);

  let session: string | null = null;
  let compareSessionBase: string | null = null;

  const configLabel = $derived.by(() => {
    const model = selectedModel ? (selectedModel.split('/').pop() ?? selectedModel) : '';
    if (!loraPath) return model;
    const adapter = trainedAdapters.find((a) => a.path === loraPath);
    return adapter ? adapter.name : `${model} + ${loraPath.split('/').pop() ?? 'LoRA'}`;
  });

  const autoTuneBadge = $derived.by(() => {
    const d = resolvedDefaults;
    if (!d || !selectedModel) return '';
    const parts: string[] = [];
    if (d.family) parts.push(d.family);
    if (visibility.showThinkingControls) {
      parts.push(params.noThinking ? 'instruct' : 'thinking');
    }
    if (d.quant_bits != null) parts.push(`${d.quant_bits}-bit`);
    if (d.temperature != null) parts.push(`t=${d.temperature}`);
    return parts.join(' · ');
  });

  const models = $derived(modelsStore.models.filter((m) => modelMatchesAccepts(m, 'any_chat')));
  const nonChatCount = $derived(modelsStore.models.length - models.length);
  const visibility = $derived(visibilityForProfile(selectedProfile, params));
  const incompatibleChatModel = $derived(
    !!selectedProfile && selectedProfile.category !== 'unknown' && !modelMatchesAccepts(selectedProfile, 'any_chat'),
  );

  $effect(() => {
    const model = selectedModel;
    const mode = params.samplingMode;
    const thinking = !params.noThinking;
    if (!model) {
      defaultsSource = '';
      resolvedDefaults = null;
      return;
    }
    const modelChanged = model !== defaultsSource;
    if (modelChanged) {
      defaultsSource = model;
      params.temperature = null;
      params.topK = null;
      params.topP = null;
      params.minP = null;
      params.repetitionPenalty = null;
      params.frequencyPenalty = null;
      params.presencePenalty = null;
      params.maxTokens = DEFAULT_MAX_TOKENS;
    }
    getModelDefaults(model, mode, thinking)
      .then((d) => {
        if (selectedModel !== model || params.samplingMode !== mode || !params.noThinking !== thinking) return;
        resolvedDefaults = d;
        if (modelChanged && d.max_new_tokens != null) params.maxTokens = normalizeMaxTokensValue(d.max_new_tokens);
      })
      .catch(() => {});
  });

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
      if (!cancelled && selectedModel.trim() === model) selectedProfile = profile;
    });
    return () => {
      cancelled = true;
    };
  });

  $effect(() => {
    const paths = params.imagePaths.split(',').map((s) => s.trim()).filter((p) => p.startsWith('/'));
    if (paths.length === 0) {
      attachedImageUrls = [];
      return;
    }
    let cancelled = false;
    void Promise.all(paths.map((p) => allowAssetFile(p).then(() => assetUrl(p)).catch(() => null))).then((urls) => {
      if (!cancelled) attachedImageUrls = urls.filter((u): u is string => u !== null);
    });
    return () => {
      cancelled = true;
    };
  });

  $effect(() => {
    const fallback = configStore.config?.default_model?.trim();
    if (!selectedModel && !page.url.searchParams.get('model') && fallback) {
      const cached = modelsStore.byReference(fallback);
      if (!cached || modelMatchesAccepts(cached, 'any_chat')) selectedModel = fallback;
    }
  });

  onMount(() => {
    const modelParam = page.url.searchParams.get('model');
    if (modelParam) selectedModel = modelParam;
    const loraParam = page.url.searchParams.get('lora');
    if (loraParam) {
      loraPath = loraParam;
      loraCustomPath = true;
    }
    listTrainedAdapters()
      .then((a) => {
        trainedAdapters = a;
        if (loraPath && a.some((item) => item.path === loraPath)) loraCustomPath = false;
      })
      .catch(() => {});
  });

  onDestroy(() => {
    if (session) void stopChat(session).catch(() => {});
    if (compareSessionBase) void stopChat(compareSessionBase).catch(() => {});
  });

  const scrollToBottom = async () => {
    await tick();
    if (messagesEl) messagesEl.scrollTop = messagesEl.scrollHeight;
  };
  const activeToolsList = () =>
    [enableWebSearch && 'web_search', enablePython && 'python', enableBash && 'bash'].filter(
      (t): t is string => Boolean(t),
    );
  const updateMsgAt = (idx: number, fn: (m: ChatMessage) => ChatMessage) => {
    messages = messages.map((m, i) => (i === idx ? fn(m) : m));
  };
  const specFor = (prompt: string, loraOverride?: string) =>
    buildInferSpec({ model: selectedModel, lora: loraOverride, prompt, systemMessage, params, visibility });

  function toggleThinking(idx: number) {
    const next = new Set(expandedThinking);
    if (next.has(idx)) next.delete(idx);
    else next.add(idx);
    expandedThinking = next;
  }

  async function continueAfterTools(assistantIdx: number) {
    const msg = messages[assistantIdx];
    if (!msg || isGenerating) return;
    const calls = msg.tool_calls ?? [];
    const statusMap = msg.toolStatus ?? {};
    const turn = msg.agentTurn ?? 0;
    if (!calls.length || turn >= MAX_AGENT_TURNS) return;
    if (calls.some((c) => statusMap[c.id] === 'pending' || statusMap[c.id] === 'running')) return;
    if (!calls.some((c) => statusMap[c.id] === 'done')) return;
    const history = buildHistoryTurns(messages);
    const nextIdx = messages.length;
    messages = [...messages, { role: 'assistant', content: '', isStreaming: true, agentTurn: turn + 1 }];
    await scrollToBottom();
    await runSingleReply(history, '', nextIdx, turn + 1);
  }

  async function executeToolCall(assistantIdx: number, call: ParsedToolCall, autoContinue = true) {
    if (!messages[assistantIdx]) return;
    updateMsgAt(assistantIdx, (m) => ({ ...m, toolStatus: { ...(m.toolStatus ?? {}), [call.id]: 'running' } }));
    let exec: ToolExecResult;
    try {
      exec = await runSandboxedTool(call.name, parseToolArgs(call.arguments), call.approval_token, true);
    } catch (e) {
      exec = {
        tool: call.name, ok: false, content: `Tool error: ${errorMessage(e)}`,
        stdout: '', stderr: errorMessage(e), exit_code: 1, timed_out: false, duration_ms: 0, citations: [],
      };
    }
    updateMsgAt(assistantIdx, (m) => ({
      ...m,
      toolStatus: { ...(m.toolStatus ?? {}), [call.id]: 'done' },
      toolResults: { ...(m.toolResults ?? {}), [call.id]: exec },
    }));
    messages = [...messages, { role: 'tool', tool_call_id: call.id, tool_name: call.name, content: exec.content }];
    await scrollToBottom();
    if (autoContinue) await continueAfterTools(assistantIdx);
  }

  async function skipToolCall(assistantIdx: number, call: ParsedToolCall) {
    updateMsgAt(assistantIdx, (m) => ({ ...m, toolStatus: { ...(m.toolStatus ?? {}), [call.id]: 'skipped' } }));
    messages = [...messages, { role: 'tool', tool_call_id: call.id, tool_name: call.name, content: '[Tool execution skipped by user.]' }];
    await continueAfterTools(assistantIdx);
  }

  async function runSingleReply(history: ChatTurn[], prompt: string, assistantIdx: number, agentTurn: number) {
    isGenerating = true;
    inferenceStatus = 'loading';
    const mine = crypto.randomUUID();
    session = mine;
    compareSessionBase = null;
    let content = '', thinking = '', finalized = false;
    try {
      await streamChat(specFor(prompt, loraPath || undefined), history, mine, activeToolsList(), (ev) => {
        if (ev.type === 'token' && ev.session_id === mine) {
          inferenceStatus = 'generating';
          thinking += ev.thinking;
          content += ev.text;
          updateMsgAt(assistantIdx, (m) => ({ ...m, content, thinking: thinking || undefined }));
          void scrollToBottom();
        } else if (ev.type === 'done' && ev.metrics.session_id === mine) {
          finalized = true;
          const m = ev.metrics;
          const statusInit: Record<string, 'pending'> = {};
          for (const c of m.tool_calls ?? []) statusInit[c.id] = 'pending';
          updateMsgAt(assistantIdx, (prev) => ({
            ...prev,
            content: m.truncated_thinking ? TRUNCATED_THINKING_REPLY : m.response_text,
            thinking: m.thinking ?? undefined,
            isStreaming: false,
            metrics: m,
            tool_calls: m.tool_calls?.length ? m.tool_calls : undefined,
            toolStatus: m.tool_calls?.length ? statusInit : undefined,
            agentTurn,
          }));
          session = null; isGenerating = false; inferenceStatus = 'done';
          void scrollToBottom();
          if (toolApprovalMode === 'auto' && m.tool_calls?.length && agentTurn < MAX_AGENT_TURNS && !m.stopped) {
            void (async () => {
              for (const call of m.tool_calls ?? []) await executeToolCall(assistantIdx, call, false);
              await continueAfterTools(assistantIdx);
            })();
          }
        } else if (ev.type === 'error' && ev.session_id === mine) {
          finalized = true; error = ev.error;
          messages = messages.filter((msg, i) => !(i === assistantIdx && msg.isStreaming));
          session = null; isGenerating = false; inferenceStatus = 'idle';
        }
      });
      if (!finalized) {
        updateMsgAt(assistantIdx, (prev) => ({ ...prev, isStreaming: false }));
        if (session === mine) session = null;
        isGenerating = false; inferenceStatus = 'done';
      }
    } catch (e) {
      error = errorMessage(e);
      messages = messages.filter((_, i) => i !== assistantIdx);
      session = null; isGenerating = false; inferenceStatus = 'idle';
    }
  }

  async function runCompareAbReply(history: ChatTurn[], prompt: string, assistantIdx: number) {
    isGenerating = true; inferenceStatus = 'loading';
    const adapterId = crypto.randomUUID(), baseId = crypto.randomUUID();
    session = adapterId; compareSessionBase = baseId;
    let aContent = '', aThink = '', bContent = '', bThink = '';
    let aDone = false, bDone = false;
    const maybeFinish = () => {
      if (aDone && bDone) {
        session = null; compareSessionBase = null; isGenerating = false; inferenceStatus = 'done';
      }
    };
    const pump = (id: string, isBase: boolean) =>
      streamChat(specFor(prompt, isBase ? undefined : loraPath || undefined), history, id, null, (ev) => {
        if (ev.type === 'token' && ev.session_id === id) {
          inferenceStatus = 'generating';
          if (isBase) {
            bThink += ev.thinking; bContent += ev.text;
            updateMsgAt(assistantIdx, (m) => ({
              ...m, abBase: { ...(m.abBase ?? { content: '', isStreaming: true }), content: bContent, thinking: bThink || undefined, isStreaming: true },
            }));
          } else {
            aThink += ev.thinking; aContent += ev.text;
            updateMsgAt(assistantIdx, (m) => ({ ...m, content: aContent, thinking: aThink || undefined }));
          }
          void scrollToBottom();
        } else if (ev.type === 'done' && ev.metrics.session_id === id) {
          const text = ev.metrics.truncated_thinking ? TRUNCATED_THINKING_REPLY : ev.metrics.response_text;
          if (isBase) {
            bDone = true;
            updateMsgAt(assistantIdx, (m) => ({ ...m, abBase: { content: text, thinking: ev.metrics.thinking ?? undefined, isStreaming: false, metrics: ev.metrics } }));
          } else {
            aDone = true;
            updateMsgAt(assistantIdx, (m) => ({ ...m, content: text, thinking: ev.metrics.thinking ?? undefined, isStreaming: false, metrics: ev.metrics }));
          }
          maybeFinish();
        } else if (ev.type === 'error' && ev.session_id === id) {
          if (isBase) {
            bDone = true;
            updateMsgAt(assistantIdx, (m) => ({ ...m, abBase: { ...(m.abBase ?? { content: '', isStreaming: false }), isStreaming: false, error: ev.error } }));
          } else {
            aDone = true; error = `Adapter error: ${ev.error}`;
            updateMsgAt(assistantIdx, (m) => ({ ...m, isStreaming: false }));
          }
          maybeFinish();
        }
      });
    try {
      await Promise.all([pump(baseId, true), pump(adapterId, false)]);
      if (!aDone || !bDone) { aDone = true; bDone = true; maybeFinish(); }
    } catch (e) {
      error = errorMessage(e); session = null; compareSessionBase = null; isGenerating = false; inferenceStatus = 'idle';
      updateMsgAt(assistantIdx, (m) => ({ ...m, isStreaming: false, abBase: m.abBase ? { ...m.abBase, isStreaming: false } : undefined }));
    }
  }

  async function sendPromptText(prompt: string) {
    if (!prompt.trim() || isGenerating) return;
    if (!selectedModel) { error = 'Choose a model first.'; return; }
    if (incompatibleChatModel) {
      error = selectedProfile?.unsupported_reason ?? `${selectedProfile?.family ?? selectedModel} is not a chat model.`;
      return;
    }
    error = null;
    const history = buildHistoryTurns(messages);
    const isAb = compareAb && loraPath.trim().length > 0;
    const assistantIdx = messages.length + 1;
    messages = [...messages, { role: 'user', content: prompt }, { role: 'assistant', content: '', isStreaming: true, agentTurn: 0, abBase: isAb ? { content: '', isStreaming: true } : undefined }];
    await scrollToBottom();
    if (isAb) await runCompareAbReply(history, prompt, assistantIdx);
    else await runSingleReply(history, prompt, assistantIdx, 0);
  }

  async function handleSend() {
    if (!userInput.trim() || isGenerating) return;
    const prompt = userInput.trim();
    userInput = '';
    await sendPromptText(prompt);
  }
  async function handleStop() {
    if (session) await stopChat(session).catch(() => {});
    if (compareSessionBase) await stopChat(compareSessionBase).catch(() => {});
  }
  async function clearChat() {
    if (isGenerating) {
      await handleStop();
      session = null; compareSessionBase = null; isGenerating = false; inferenceStatus = 'idle';
    }
    messages = []; error = null;
  }
  async function copyMessage(idx: number) {
    const msg = messages[idx];
    if (!msg) return;
    await navigator.clipboard.writeText(msg.thinking ? `<think>\n${msg.thinking}\n</think>\n${msg.content}` : msg.content);
    copiedIdx = idx;
    toastStore.success('Copied reply');
    setTimeout(() => { if (copiedIdx === idx) copiedIdx = null; }, 1400);
  }
  async function regenerate(idx: number) {
    if (isGenerating || idx < 1 || messages[idx]?.role !== 'assistant') return;
    let userIdx = idx - 1;
    while (userIdx >= 0 && messages[userIdx]?.role !== 'user') userIdx--;
    const userMsg = userIdx >= 0 ? messages[userIdx] : null;
    if (!userMsg || userMsg.role !== 'user') return;
    messages = messages.slice(0, userIdx);
    await sendPromptText(userMsg.content);
  }
  async function attachImageFile() {
    try {
      const picked = await pickFile('Attach image for vision model');
      if (!picked) return;
      const existing = params.imagePaths.split(',').map((s) => s.trim()).filter(Boolean);
      if (!existing.includes(picked)) params.imagePaths = [...existing, picked].join(', ');
    } catch (e) { error = errorMessage(e); }
  }
  async function attachVideoDir() {
    try {
      const picked = await pickDirectory('Select video frames directory');
      if (!picked) return;
      const existing = params.videoPaths.split(',').map((s) => s.trim()).filter(Boolean);
      if (!existing.includes(picked)) params.videoPaths = [...existing, picked].join(', ');
    } catch (e) { error = errorMessage(e); }
  }
</script>

<div class="flex h-full min-h-0 overflow-hidden">
  <div class="flex flex-1 min-w-0 flex-col h-full min-h-0">
    <div class="flex-shrink-0 px-4 py-3 bg-[var(--paper-card)] border-b border-[var(--paper-border)]">
      <ChatHeaderBar
        {models}
        {trainedAdapters}
        bind:selectedModel
        bind:loraPath
        bind:loraCustomPath
        bind:maxTokens={params.maxTokens}
        bind:showParams
        bind:showThinking
        showThinkingToggle={visibility.showThinkingControls}
        bind:compareAb
        bind:enableWebSearch
        bind:enablePython
        bind:enableBash
        bind:toolApprovalMode
        {autoTuneBadge}
        {resolvedDefaults}
        onNormalizeMaxTokens={() => (params.maxTokens = normalizeMaxTokensValue(params.maxTokens))}
        onClearChat={clearChat}
      />
    </div>

    <div class="flex-shrink-0 px-4 py-2 bg-[var(--paper-card-muted)]/60 border-b border-[var(--paper-border)]">
      <div class="flex items-center gap-2">
        <label for="inf-system" class="text-[11px] font-semibold text-surface-500 uppercase tracking-wider whitespace-nowrap">System</label>
        <input
          id="inf-system"
          type="text"
          class="flex-1 text-sm bg-transparent border-none outline-none text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)]"
          placeholder="System instruction…"
          bind:value={systemMessage}
        />
      </div>
    </div>

    <ChatMessageList
      {messages}
      {selectedModel}
      {configLabel}
      hasCompatibleModels={models.length > 0}
      {showThinking}
      {expandedThinking}
      {copiedIdx}
      {isGenerating}
      bind:messagesEl
      onPickTopic={(topic) => {
        userInput = topic + '\n' + userInput;
        document.getElementById('inf-input')?.focus();
      }}
      onToggleThinking={toggleThinking}
      onCopyMessage={copyMessage}
      onRegenerate={regenerate}
      onExecuteTool={(idx, call) => void executeToolCall(idx, call)}
      onSkipTool={(idx, call) => void skipToolCall(idx, call)}
    />

    {#if error}
      <div class="flex-shrink-0 mx-4 mb-2 p-3 rounded-lg bg-rose-50 dark:bg-rose-950/40 border border-rose-200 dark:border-rose-800 text-rose-800 dark:text-rose-200 text-sm" role="alert">
        {error}
      </div>
    {/if}

    <ChatComposer
      bind:userInput
      {selectedModel}
      {selectedProfile}
      {incompatibleChatModel}
      compatibleCount={models.length}
      {nonChatCount}
      hasMessages={messages.length > 0}
      {attachedImageUrls}
      showVisionInput={visibility.showVisionInput}
      {inferenceStatus}
      {isGenerating}
      onAttachImage={attachImageFile}
      onClearImages={() => (params.imagePaths = '')}
      onSend={handleSend}
      onStop={handleStop}
      onKeyDown={(e) => {
        if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
          e.preventDefault();
          void handleSend();
        }
      }}
    />
  </div>

  {#if showParams}
    <div class="hidden lg:flex h-full shrink-0">
      <ChatParamsPanel
        bind:params
        {resolvedDefaults}
        profile={selectedProfile}
        {visibility}
        onAttachImage={attachImageFile}
        onAttachVideo={attachVideoDir}
        onClose={() => (showParams = false)}
      />
    </div>
    <div class="fixed inset-0 z-40 flex justify-end bg-black/40 lg:hidden">
      <button type="button" class="flex-1" aria-label="Close inspector backdrop" onclick={() => (showParams = false)}></button>
      <div class="w-[min(340px,92vw)] h-full shadow-2xl">
        <ChatParamsPanel
          bind:params
          {resolvedDefaults}
          profile={selectedProfile}
          {visibility}
          onAttachImage={attachImageFile}
          onAttachVideo={attachVideoDir}
          onClose={() => (showParams = false)}
        />
      </div>
    </div>
  {/if}
</div>
