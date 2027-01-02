<script lang="ts">
  import type { CachedModel, ModelProfile } from '#lib/api.js';
  import { capabilityChips, chipToneClass } from '#lib/capabilities-ui.js';

  interface Props {
    id?: string;
    value: string;
    models: CachedModel[];
    placeholder?: string;
    error?: boolean;
    required?: boolean;
    describedBy?: string;
    activeProfile?: ModelProfile | null;
    onchange?: (next: string) => void;
  }

  let {
    id = 'model-combobox',
    value = $bindable(),
    models,
    placeholder = 'owner/name or local model path…',
    error = false,
    required = false,
    describedBy,
    activeProfile = null,
    onchange,
  }: Props = $props();

  let open = $state(false);
  let activeIdx = $state(0);
  let filterText = $state('');

  const filtered = $derived.by(() => {
    const q = filterText.trim().toLowerCase();
    if (!q) return models;
    return models.filter(
      (m) =>
        m.id.toLowerCase().includes(q) ||
        m.reference.toLowerCase().includes(q) ||
        (m.profile?.family ?? '').toLowerCase().includes(q) ||
        m.model_type.toLowerCase().includes(q),
    );
  });

  const activeChips = $derived(capabilityChips(activeProfile));

  function commit(next: string) {
    value = next;
    filterText = '';
    open = false;
    onchange?.(next);
  }

  function onInput(e: Event) {
    const next = (e.currentTarget as HTMLInputElement).value;
    value = next;
    filterText = next;
    activeIdx = 0;
    open = true;
    onchange?.(next);
  }

  function onKeydown(e: KeyboardEvent) {
    if (!open && (e.key === 'ArrowDown' || e.key === 'ArrowUp')) {
      open = true;
      filterText = '';
      activeIdx = 0;
      return;
    }
    if (!open) return;
    if (e.key === 'Escape') {
      e.preventDefault();
      open = false;
    } else if (e.key === 'ArrowDown') {
      e.preventDefault();
      activeIdx = filtered.length > 0 ? (activeIdx + 1) % filtered.length : 0;
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      activeIdx = filtered.length > 0 ? (activeIdx - 1 + filtered.length) % filtered.length : 0;
    } else if (e.key === 'Enter' && filtered[activeIdx] && filterText.trim()) {
      e.preventDefault();
      commit(filtered[activeIdx].reference);
    }
  }
</script>

<div class="relative min-w-0 flex-1">
  <div class="relative flex items-center">
    <input
      {id}
      type="text"
      role="combobox"
      aria-autocomplete="list"
      aria-expanded={open}
      aria-controls={`${id}-listbox`}
      aria-describedby={describedBy}
      aria-invalid={error ? 'true' : undefined}
      aria-required={required || undefined}
      class={['input pr-9 font-mono text-xs', error && 'border-rose-500']}
      autocomplete="off"
      autocapitalize="off"
      spellcheck="false"
      {placeholder}
      {value}
      onfocus={() => {
        filterText = '';
        open = true;
        activeIdx = 0;
      }}
      onblur={() => {
        setTimeout(() => {
          open = false;
        }, 120);
      }}
      oninput={onInput}
      onkeydown={onKeydown}
    />
    <button
      type="button"
      tabindex="-1"
      class="absolute right-2 p-1 rounded text-surface-500 hover:text-[var(--ink-primary)]"
      aria-label="Show cached models"
      onmousedown={(e) => {
        e.preventDefault();
        open = !open;
        if (open) filterText = '';
      }}
    >
      <svg width="14" height="14" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true">
        <path stroke-linecap="round" stroke-linejoin="round" d="m6 8 4 4 4-4" />
      </svg>
    </button>
  </div>

  {#if activeChips.length > 0 && !open}
    <div class="mt-1.5 flex flex-wrap gap-1">
      {#each activeChips as chip (chip.label)}
        <span class={chipToneClass(chip.tone)} title={chip.title}>{chip.label}</span>
      {/each}
    </div>
  {/if}

  {#if open && (filtered.length > 0 || models.length === 0)}
    <ul
      id={`${id}-listbox`}
      role="listbox"
      class="absolute z-40 mt-1 w-full max-h-64 overflow-y-auto scrollbar-thin rounded-xl border border-[var(--paper-border-strong)] bg-[var(--paper-card)] shadow-xl p-1"
    >
      {#if filtered.length === 0}
        <li class="px-3 py-2 text-xs text-surface-500">
          Press Enter to use Hugging Face ID <code class="font-mono">{value}</code>
        </li>
      {:else}
        {#each filtered as model, i (model.reference)}
          {const chips = $derived(capabilityChips(model.profile).slice(0, 4))}
          <li role="option" aria-selected={model.reference === value}>
            <button
              type="button"
              class="w-full rounded-lg px-3 py-2 text-left transition-colors {i === activeIdx
                ? 'bg-[var(--teal-soft)] text-[var(--teal-soft-ink)]'
                : 'hover:bg-[var(--paper-card-muted)]'}"
              onmousedown={(e) => {
                e.preventDefault();
                commit(model.reference);
              }}
              onmouseenter={() => (activeIdx = i)}
            >
              <div class="flex items-center justify-between gap-2">
                <span class="truncate text-xs font-semibold">{model.id}</span>
                <span class="font-mono text-[11px] opacity-70 shrink-0">{model.size_formatted}</span>
              </div>
              <div class="mt-1 flex flex-wrap items-center gap-1">
                <span class="text-[11px] opacity-75">{model.profile?.family ?? model.model_type}</span>
                {#each chips as chip (chip.label)}
                  <span class="{chipToneClass(chip.tone)} text-[10px] py-0">{chip.label}</span>
                {/each}
              </div>
            </button>
          </li>
        {/each}
      {/if}
    </ul>
  {/if}
</div>
