<script lang="ts">
  import type { ModelProfile } from '#lib/api.js';

  interface Props {
    userInput: string;
    selectedModel: string;
    selectedProfile: ModelProfile | null;
    incompatibleChatModel: boolean;
    compatibleCount: number;
    nonChatCount: number;
    hasMessages: boolean;
    attachedImageUrls: string[];
    showVisionInput: boolean;
    inferenceStatus: 'idle' | 'loading' | 'generating' | 'done';
    isGenerating: boolean;
    onAttachImage: () => void;
    onClearImages: () => void;
    onSend: () => void;
    onStop: () => void;
    onKeyDown: (e: KeyboardEvent) => void;
  }

  let {
    userInput = $bindable(),
    selectedModel,
    selectedProfile,
    incompatibleChatModel,
    compatibleCount,
    nonChatCount,
    hasMessages,
    attachedImageUrls,
    showVisionInput,
    inferenceStatus,
    isGenerating,
    onAttachImage,
    onClearImages,
    onSend,
    onStop,
    onKeyDown,
  }: Props = $props();
</script>

<div class="flex-shrink-0 p-4 bg-white dark:bg-surface-800 border-t border-surface-200 dark:border-surface-700">
  {#if incompatibleChatModel}
    <div class="mb-2 rounded-lg border border-amber-300 bg-amber-50 p-2.5 text-xs text-amber-900 dark:border-amber-700 dark:bg-amber-950/40 dark:text-amber-200" role="alert">
      {selectedProfile?.unsupported_reason ?? `${selectedProfile?.family ?? 'Selected model'} (${selectedProfile?.category}) is not a chat model.`}
    </div>
  {:else if nonChatCount > 0 && !hasMessages}
    <p class="mb-2 text-[11px] text-surface-500">
      Showing {compatibleCount} chat-compatible local model(s). {nonChatCount} specialized model(s) open in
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
      <button type="button" class="btn-ghost btn-sm text-xs" onclick={onClearImages}>Clear images</button>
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
        onclick={onAttachImage}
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
      onkeydown={onKeyDown}
      disabled={isGenerating}
    ></textarea>

    {#if isGenerating}
      <button class="btn-danger" aria-label="Stop generation" onclick={onStop}>
        <svg class="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24" aria-hidden="true">
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 10a1 1 0 011-1h4a1 1 0 011 1v4a1 1 0 01-1 1h-4a1 1 0 01-1-1v-4z" />
        </svg>
      </button>
    {:else}
      <button
        class="btn-primary"
        aria-label="Send message"
        onclick={onSend}
        disabled={!userInput.trim() || !selectedModel}
      >
        <svg class="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24" aria-hidden="true">
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 19l9 2-9-18-9 18 9-2zm0 0v-8" />
        </svg>
      </button>
    {/if}
  </div>
</div>
