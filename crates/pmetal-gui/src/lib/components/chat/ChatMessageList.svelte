<script lang="ts">
  import type { ParsedToolCall } from '#lib/api.js';
  import type { ChatMessage } from '#lib/chat.js';
  import { modelsStore } from '#lib/stores.svelte.js';
  import { renderMarkdown } from '#lib/utils.js';

  interface Props {
    messages: ChatMessage[];
    selectedModel: string;
    configLabel: string;
    hasCompatibleModels: boolean;
    showThinking: boolean;
    expandedThinking: Set<number>;
    copiedIdx: number | null;
    isGenerating: boolean;
    messagesEl?: HTMLElement | null;
    onPickTopic: (topic: string) => void;
    onToggleThinking: (idx: number) => void;
    onCopyMessage: (idx: number) => void;
    onRegenerate: (idx: number) => void;
    onExecuteTool: (assistantIdx: number, call: ParsedToolCall) => void;
    onSkipTool: (assistantIdx: number, call: ParsedToolCall) => void;
  }

  let {
    messages,
    selectedModel,
    configLabel,
    hasCompatibleModels,
    showThinking,
    expandedThinking,
    copiedIdx,
    isGenerating,
    messagesEl = $bindable(null),
    onPickTopic,
    onToggleThinking,
    onCopyMessage,
    onRegenerate,
    onExecuteTool,
    onSkipTool,
  }: Props = $props();
</script>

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
        {#if modelsStore.loaded && !hasCompatibleModels}
          <p class="text-sm text-surface-500 mb-4">Add a compatible language model to start chatting.</p>
          <a href="/models" class="btn-primary">Browse models</a>
        {:else if !selectedModel}
          <p class="text-sm text-surface-500">Choose a model above to get started.</p>
        {:else}
          <p class="text-sm text-surface-500 mb-4 break-all">{selectedModel.split('/').pop()}</p>
          <div class="flex flex-wrap gap-2 justify-center">
            {#each ['Explain a concept', 'Review code', 'Summarize text'] as topic}
              <button class="btn-secondary btn-sm" onclick={() => onPickTopic(topic)}>{topic}</button>
            {/each}
          </div>
        {/if}
      </div>
    </div>
  {:else if selectedModel}
    <div class="flex justify-center mb-2">
      <span class="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-surface-100 dark:bg-surface-800 border border-surface-200 dark:border-surface-700 text-xs text-surface-500 dark:text-surface-400">
        <svg class="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24" aria-hidden="true"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 3v2m6-2v2M9 19v2m6-2v2M5 9H3m2 6H3m18-6h-2m2 6h-2M7 19h10a2 2 0 002-2V7a2 2 0 00-2-2H7a2 2 0 00-2 2v10a2 2 0 002 2z" /></svg>
        {configLabel}
      </span>
    </div>
  {/if}

  {#each messages as message, idx}
    {#if message.role === 'user'}
      <div class="group flex justify-end gap-1 items-end" role="article" aria-label="User message">
        <button
          class="opacity-0 group-hover:opacity-100 transition-opacity p-1 rounded text-surface-400 hover:text-surface-600 dark:hover:text-surface-300"
          aria-label="Copy message"
          onclick={() => onCopyMessage(idx)}
        >
          {#if copiedIdx === idx}
            <svg class="w-3.5 h-3.5 text-green-500" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M5 13l4 4L19 7" /></svg>
          {:else}
            <svg class="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M8 16H6a2 2 0 01-2-2V6a2 2 0 012-2h8a2 2 0 012 2v2m-6 12h8a2 2 0 002-2v-8a2 2 0 00-2-2h-8a2 2 0 00-2 2v8a2 2 0 002 2z" /></svg>
          {/if}
        </button>
        <div class="max-w-[70%] bg-[var(--teal-solid)] text-[var(--teal-on-solid)] rounded-2xl rounded-tr-sm px-4 py-3 text-sm leading-relaxed whitespace-pre-wrap">
          {message.content}
        </div>
      </div>
    {:else if message.role === 'tool'}
      <div class="flex justify-start" role="article" aria-label="Tool result">
        <details class="max-w-[80%] rounded-lg border border-surface-200 dark:border-surface-700 bg-surface-50 dark:bg-surface-900/60 px-3 py-2 text-xs">
          <summary class="cursor-pointer select-none font-mono font-medium text-surface-600 dark:text-surface-300">
            Tool result: {message.tool_name ?? 'tool'} ({message.content.length} chars)
          </summary>
          <pre class="mt-2 max-h-60 overflow-auto whitespace-pre-wrap font-mono text-[11px] text-surface-700 dark:text-surface-300">{message.content}</pre>
        </details>
      </div>
    {:else if message.abBase}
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
      <div class="group flex justify-start gap-1 items-end" role="article" aria-label="Assistant message">
        <div class="max-w-[80%] space-y-2">
          {#if message.thinking && showThinking}
            <div class="border border-surface-200 dark:border-surface-700 rounded-lg overflow-hidden">
              <button
                class="w-full flex items-center justify-between px-3 py-2 text-xs text-surface-500 dark:text-surface-400 hover:bg-surface-100 dark:hover:bg-surface-800 transition-colors"
                aria-expanded={expandedThinking.has(idx)}
                onclick={() => onToggleThinking(idx)}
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
                        <button class="btn-primary btn-sm text-xs" disabled={isGenerating} onclick={() => onExecuteTool(idx, call)}>Run (Sandboxed)</button>
                        <button class="btn-ghost btn-sm text-xs" disabled={isGenerating} onclick={() => onSkipTool(idx, call)}>Skip</button>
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

        {#if !message.isStreaming}
          <div class="flex flex-col gap-0.5 opacity-0 group-hover:opacity-100 transition-opacity">
            <button
              class="p-1 rounded text-surface-400 hover:text-surface-600 dark:hover:text-surface-300"
              aria-label="Copy response"
              onclick={() => onCopyMessage(idx)}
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
              onclick={() => onRegenerate(idx)}
            >
              <svg class="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15" /></svg>
            </button>
          </div>
        {/if}
      </div>
    {/if}
  {/each}
</div>
