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
    TrainedAdapter,
    ModelDefaults,
    ModelProfile,
    ParsedToolCall,
    ToolExecResult,
    ChatTurn,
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
    type ChatMessage,
    type ProfileVisibility,
  } from '#lib/chat.js';
  import { isLocalPath, looksLikeHubId, modelMatchesAccepts } from '#lib/forms.js';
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
    if (adapter) return adapter.name;
    return `${model} + ${loraPath.split('/').pop() ?? 'LoRA'}`;
  });

  const autoTuneBadge = $derived.by(() => {
    const d = resolvedDefaults;
    if (!d || !selectedModel) return '';
    const parts: string[] = [];
    if (d.family) parts.push(d.family);
    parts.push(params.noThinking ? 'instruct' : 'thinking');
    if (d.quant_bits != null) parts.push(`${d.quant_bits}-bit`);
    if (d.temperature != null) parts.push(`t=${d.temperature}`);
    return parts.join(' · ');
  });

  const models = $derived(modelsStore.models.filter((m) => modelMatchesAccepts(m, 'any_chat')));
  const nonChatCount = $derived(modelsStore.models.length - models.length);

  const visibility = $derived<ProfileVisibility>({
    showReasoningEffort:
      !selectedProfile || selectedProfile.category === 'unknown' || selectedProfile.capabilities.reasoning_effort,
    showAneControls:
      !selectedProfile ||
      selectedProfile.category === 'unknown' ||
      selectedProfile.capabilities.ane ||
      params.backend === 'ane',
    showMtpControls:
      !selectedProfile ||
      selectedProfile.category === 'unknown' ||
      selectedProfile.capabilities.mtp ||
      params.mtp,
    showMoeControls:
      !selectedProfile || selectedProfile.category === 'unknown' || selectedProfile.capabilities.moe,
    showPleControls:
      !selectedProfile || selectedProfile.category === 'unknown' || selectedProfile.capabilities.ple,
    showLoopControls:
      !selectedProfile ||
      selectedProfile.category === 'unknown' ||
      selectedProfile.capabilities.looped_depth,
    showVisionInput:
      !selectedProfile ||
      selectedProfile.category === 'unknown' ||
      selectedProfile.capabilities.chat_vision,
    showVideoInput:
      !selectedProfile ||
      selectedProfile.category === 'unknown' ||
      selectedProfile.capabilities.video_input,
  });

  const incompatibleChatModel = $derived(
    !!selectedProfile &&
      selectedProfile.category !== 'unknown' &&
      !modelMatchesAccepts(selectedProfile, 'any_chat'),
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
        if (modelChanged && d.max_new_tokens != null) {
          params.maxTokens = normalizeMaxTokensValue(d.max_new_tokens);
        }
      })
      .catch((err) => {
        console.warn('Failed to load model sampling defaults:', err);
      });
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
    const raw = params.imagePaths.trim();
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
      if (!cancelled) attachedImageUrls = urls.filter((u): u is string => u !== null);
    });
    return () => {
      cancelled = true;
    };
  });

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
    listTrainedAdapters()
      .then((a) => {
        trainedAdapters = a;
        if (loraPath && a.some((item) => item.path === loraPath)) loraCustomPath = false;
      })
      .catch((err) => {
        console.warn('Failed to load trained adapters:', err);
      });
  });

  onDestroy(() => {
    if (session) void stopChat(session).catch(() => {});
    if (compareSessionBase) void stopChat(compareSessionBase).catch(() => {});
  });

  async function scrollToBottom() {
    await tick();
    if (messagesEl) messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  function activeToolsList(): string[] {
    const tools: string[] = [];
    if (enableWebSearch) tools.push('web_search');
    if (enablePython) tools.push('python');
    if (enableBash) tools.push('bash');
    return tools;
  }

  function updateMsgAt(idx: number, update: (m: ChatMessage) => ChatMessage) {
    messages = messages.map((m, i) => (i === idx ? update(m) : m));
  }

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
    if (calls.length === 0) return;
    const statusMap = msg.toolStatus ?? {};
    if (calls.some((c) => statusMap[c.id] === 'pending' || statusMap[c.id] === 'running')) return;
    const turn = msg.agentTurn ?? 0;
    if (turn >= MAX_AGENT_TURNS) return;
    if (!calls.some((c) => statusMap[c.id] === 'done')) return;

    const history = buildHistoryTurns(messages);
    const nextIdx = messages.length;
    messages = [...messages, { role: 'assistant', content: '', isStreaming: true, agentTurn: turn + 1 }];
    await scrollToBottom();
    await runSingleReply(history, '', nextIdx, turn + 1);
  }

  async function executeToolCall(assistantIdx: number, call: ParsedToolCall, autoContinue = true) {
    if (!messages[assistantIdx]) return;
    updateMsgAt(assistantIdx, (m) => ({
      ...m,
      toolStatus: { ...(m.toolStatus ?? {}), [call.id]: 'running' },
    }));
    let exec: ToolExecResult;
    try {
      exec = await runSandboxedTool(call.name, parseToolArgs(call.arguments), call.approval_token, true);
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
      { role: 'tool', tool_call_id: call.id, tool_name: call.name, content: exec.content },
    ];
    await scrollToBottom();
    if (autoContinue) await continueAfterTools(assistantIdx);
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

  function specFor(prompt: string, loraOverride: string | undefined) {
    return buildInferSpec({
      model: selectedModel,
      lora: loraOverride,
      prompt,
      systemMessage,
      params,
      visibility,
    });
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
    let finalized = false;

    try {
      await streamChat(specFor(prompt, loraPath || undefined), history, mine, activeToolsList(), (ev) => {
        if (ev.type === 'token' && ev.session_id === mine) {
          inferenceStatus = 'generating';
          thinking += ev.thinking;
          content += ev.text;
          updateMsgAt(assistantIdx, (m) => ({ ...m, content, thinking: thinking || undefined }));
          void scrollToBottom();
        } else if (ev.type === 'done' && ev.metrics.session_id === mine) {
          const metrics = ev.metrics;
          finalized = true;
          const reply = metrics.truncated_thinking ? TRUNCATED_THINKING_REPLY : metrics.response_text;
          const initialStatus: Record<string, 'pending' | 'running' | 'done' | 'skipped'> = {};
          for (const call of metrics.tool_calls ?? []) initialStatus[call.id] = 'pending';
          updateMsgAt(assistantIdx, (m) => ({
            ...m,
            content: reply,
            thinking: metrics.thinking ?? undefined,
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
        } else if (ev.type === 'error' && ev.session_id === mine) {
          finalized = true;
          error = ev.error;
          messages = messages.filter((m, i) => !(i === assistantIdx && m.isStreaming));
          session = null;
          isGenerating = false;
          inferenceStatus = 'idle';
        }
      });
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
        streamChat(specFor(prompt, undefined), history, baseId, null, (ev) => {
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
            baseFinished = true;
            updateMsgAt(assistantIdx, (m) => ({
              ...m,
              abBase: {
                content: ev.metrics.truncated_thinking ? TRUNCATED_THINKING_REPLY : ev.metrics.response_text,
                thinking: ev.metrics.thinking ?? undefined,
                isStreaming: false,
                metrics: ev.metrics,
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
        streamChat(specFor(prompt, loraPath || undefined), history, adapterId, null, (ev) => {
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
            adapterFinished = true;
            updateMsgAt(assistantIdx, (m) => ({
              ...m,
              content: ev.metrics.truncated_thinking ? TRUNCATED_THINKING_REPLY : ev.metrics.response_text,
              thinking: ev.metrics.thinking ?? undefined,
              isStreaming: false,
              metrics: ev.metrics,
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
    const history = buildHistoryTurns(messages);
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
    if (session) await stopChat(session).catch(console.error);
    if (compareSessionBase) await stopChat(compareSessionBase).catch(console.error);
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

  async function copyMessage(idx: number) {
    const msg = messages[idx];
    if (!msg) return;
    const text = msg.thinking ? `<think>\n${msg.thinking}\n</think>\n${msg.content}` : msg.content;
    await navigator.clipboard.writeText(text);
    copiedIdx = idx;
    setTimeout(() => {
      if (copiedIdx === idx) copiedIdx = null;
    }, 1500);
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
    } catch (e) {
      error = errorMessage(e);
    }
  }

  async function attachVideoDir() {
    try {
      const picked = await pickDirectory('Select video frames directory');
      if (!picked) return;
      const existing = params.videoPaths.split(',').map((s) => s.trim()).filter(Boolean);
      if (!existing.includes(picked)) params.videoPaths = [...existing, picked].join(', ');
    } catch (e) {
      error = errorMessage(e);
    }
  }

  function handleKeyDown(e: KeyboardEvent) {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      void handleSend();
    }
  }
</script>

<div class="flex flex-col h-full min-h-0">
  <div class="flex-shrink-0 max-h-[45%] overflow-y-auto scrollbar-thin px-4 py-3 bg-white dark:bg-surface-800 border-b border-surface-200 dark:border-surface-700">
    <ChatHeaderBar
      {models}
      {trainedAdapters}
      bind:selectedModel
      bind:loraPath
      bind:loraCustomPath
      bind:maxTokens={params.maxTokens}
      bind:showParams
      bind:showThinking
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

    {#if showParams}
      <ChatParamsPanel
        bind:params
        {resolvedDefaults}
        {visibility}
        onAttachImage={attachImageFile}
        onAttachVideo={attachVideoDir}
      />
    {/if}
  </div>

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
    <div class="flex-shrink-0 mx-4 mb-2 p-3 rounded-lg bg-red-50 dark:bg-red-900/20 border border-red-200 dark:border-red-800 text-red-700 dark:text-red-300 text-sm" role="alert">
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
    onKeyDown={handleKeyDown}
  />
</div>
