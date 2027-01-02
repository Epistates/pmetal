<script lang="ts">
  import type { CachedModel, ModelDefaults, TrainedAdapter } from '#lib/api.js';
  import { modelsStore } from '#lib/stores.svelte.js';

  interface Props {
    models: CachedModel[];
    trainedAdapters: TrainedAdapter[];
    selectedModel: string;
    loraPath: string;
    loraCustomPath: boolean;
    maxTokens: number;
    showParams: boolean;
    showThinking: boolean;
    showThinkingToggle?: boolean;
    compareAb: boolean;
    enableWebSearch: boolean;
    enablePython: boolean;
    enableBash: boolean;
    toolApprovalMode: 'ask' | 'auto';
    autoTuneBadge: string;
    resolvedDefaults: ModelDefaults | null;
    onNormalizeMaxTokens: () => void;
    onClearChat: () => void;
  }

  let {
    models,
    trainedAdapters,
    selectedModel = $bindable(),
    loraPath = $bindable(),
    loraCustomPath = $bindable(),
    maxTokens = $bindable(),
    showParams = $bindable(),
    showThinking = $bindable(),
    showThinkingToggle = true,
    compareAb = $bindable(),
    enableWebSearch = $bindable(),
    enablePython = $bindable(),
    enableBash = $bindable(),
    toolApprovalMode = $bindable(),
    autoTuneBadge,
    resolvedDefaults,
    onNormalizeMaxTokens,
    onClearChat,
  }: Props = $props();

  const abActive = $derived(compareAb && loraPath.trim().length > 0);
</script>

<div class="flex items-center gap-3 flex-wrap">
  <div class="flex-1 min-w-[200px] max-w-[400px]">
    <label for="inf-model" class="sr-only">Select chat model</label>
    <select id="inf-model" class="input text-sm" bind:value={selectedModel}>
      <option value="">
        {!modelsStore.loaded && modelsStore.loading && models.length === 0
          ? 'Scanning local models…'
          : 'Select a chat model...'}
      </option>
      {#each models as model (model.reference)}
        <option value={model.reference}>
          {model.id.split('/').pop()} ({model.profile?.family ?? model.model_type} · {model.size_formatted})
        </option>
      {/each}
    </select>
  </div>

  <div class="flex-1 min-w-[160px] max-w-[320px]">
    <label for="inf-lora" class="sr-only">LoRA adapter</label>
    {#if trainedAdapters.length > 0 && !loraCustomPath}
      <select
        id="inf-lora"
        class="input text-sm"
        bind:value={loraPath}
        onchange={(e) => {
          const selectedValue = (e.target as HTMLSelectElement).value;
          if (selectedValue === '__custom__') {
            loraCustomPath = true;
            loraPath = '';
            return;
          }
          const adapter = trainedAdapters.find((a) => a.path === selectedValue);
          if (adapter?.base_model) {
            const match = models.find(
              (m) =>
                m.id === adapter.base_model ||
                m.reference === adapter.base_model ||
                m.id.endsWith('/' + adapter.base_model),
            );
            if (match) selectedModel = match.reference;
          }
        }}
      >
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
          <button
            type="button"
            class="btn-ghost btn-sm text-xs"
            onclick={() => {
              loraCustomPath = false;
              loraPath = '';
            }}
          >
            List
          </button>
        {/if}
      </div>
    {/if}
  </div>

  <div class="flex items-center gap-1.5">
    <label class="text-xs font-medium text-surface-500 whitespace-nowrap" for="inf-maxtok">Max tokens</label>
    <input
      id="inf-maxtok"
      type="number"
      class="input text-sm w-24 tabular-nums"
      min="1"
      step="1"
      bind:value={maxTokens}
      onblur={onNormalizeMaxTokens}
    />
  </div>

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

  {#if showThinkingToggle}
    <label class="flex items-center gap-2 text-sm cursor-pointer">
      <input type="checkbox" class="rounded" bind:checked={showThinking} />
      <span class="text-surface-600 dark:text-surface-400">Show thinking</span>
    </label>
  {/if}

  {#if loraPath.trim()}
    <label class="flex items-center gap-2 text-sm cursor-pointer" title="Stream Base model and Fine-tuned Adapter side by side">
      <input type="checkbox" class="rounded" bind:checked={compareAb} />
      <span class="text-surface-600 dark:text-surface-400">Compare A/B</span>
    </label>
  {/if}

  <div class="flex items-center gap-2 rounded-lg border border-surface-200 dark:border-surface-700 px-2.5 py-1 text-xs">
    <span class="font-medium text-surface-500 uppercase tracking-wide">Tools</span>
    <label class="flex items-center gap-1 cursor-pointer">
      <input type="checkbox" class="rounded" bind:checked={enableWebSearch} disabled={abActive} />
      <span>Web Search</span>
    </label>
    <label class="flex items-center gap-1 cursor-pointer">
      <input type="checkbox" class="rounded" bind:checked={enablePython} disabled={abActive} />
      <span>Python</span>
    </label>
    <label class="flex items-center gap-1 cursor-pointer">
      <input type="checkbox" class="rounded" bind:checked={enableBash} disabled={abActive} />
      <span>Bash</span>
    </label>
    {#if enableWebSearch || enablePython || enableBash}
      <select
        class="bg-transparent text-xs font-medium text-surface-700 dark:text-surface-300 outline-none"
        aria-label="Tool approval mode"
        bind:value={toolApprovalMode}
      >
        <option value="ask">Ask</option>
        <option value="auto">Auto</option>
      </select>
    {/if}
  </div>

  {#if autoTuneBadge}
    <span
      class="hidden lg:inline-flex items-center gap-1 rounded-full bg-accent-500/10 px-2.5 py-0.5 text-xs font-medium text-accent-700 dark:text-accent-300"
      title="Automatic model-card & quantization-aware sampling parameters"
    >
      {resolvedDefaults?.auto_tuned ? 'Auto-tuned:' : 'Defaults:'} {autoTuneBadge}
    </span>
  {/if}

  <button class="btn-ghost btn-sm text-surface-500" aria-label="Clear conversation" onclick={onClearChat}>
    <svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24" aria-hidden="true">
      <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16" />
    </svg>
  </button>
</div>
