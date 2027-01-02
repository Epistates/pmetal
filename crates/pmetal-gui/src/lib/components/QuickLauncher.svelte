<script lang="ts">
  import { onMount, onDestroy } from 'svelte';
  import { goto } from '$app/navigation';
  import { SECTIONS } from '#lib/nav.js';
  import { modelsStore } from '#lib/stores.svelte.js';
  import { recipesFor } from '#lib/recipes.js';

  interface LaunchEntry {
    id: string;
    label: string;
    detail: string;
    kind: 'page' | 'model' | 'recipe' | 'action';
    path?: string;
    run?: () => void | Promise<void>;
  }

  let {
    open = $bindable(false),
    onToggleTheme,
  }: {
    open: boolean;
    onToggleTheme?: () => void | Promise<void>;
  } = $props();

  let query = $state('');
  let selectedIdx = $state(0);
  let inputEl: HTMLInputElement | undefined = $state();
  let dialog = $state<HTMLDialogElement>();
  let unlistenTray: (() => void) | null = null;

  function fuzzyScore(needle: string, haystack: string): number {
    if (!needle) return 1;
    const h = haystack.toLowerCase();
    const n = needle.toLowerCase();
    const direct = h.indexOf(n);
    if (direct === 0) return 100;
    if (direct > 0) return 60 - Math.min(30, direct);
    let qi = 0;
    let score = 0;
    let streak = 0;
    for (let i = 0; i < h.length && qi < n.length; i++) {
      if (h[i] === n[qi]) {
        qi++;
        streak++;
        score += 2 + streak;
      } else {
        streak = 0;
      }
    }
    return qi === n.length ? score : 0;
  }

  function modelLaunchMeta(m: (typeof modelsStore.models)[number]): { path: string; detail: string } {
    const cat = m.profile?.category ?? 'unknown';
    const enc = encodeURIComponent(m.reference);
    const fam = m.profile?.family ?? 'Model';
    if (cat === 'refused') return { path: '/models', detail: m.profile?.unsupported_reason ?? 'Unsupported architecture' };
    if (cat === 'tts') return { path: `/run/speak?model=${enc}`, detail: `${fam} · Speak` };
    if (cat === 'asr') return { path: `/run/transcribe?model=${enc}`, detail: `${fam} · Transcribe` };
    if (cat === 'forced_aligner') return { path: `/run/transcribe?aligner=${enc}`, detail: `${fam} · Forced aligner` };
    if (cat === 'image_gen') return { path: `/run/image?model=${enc}`, detail: `${fam} · Image generation` };
    if (cat === 'image_sr') return { path: `/run/upscale?model=${enc}`, detail: `${fam} · Upscale` };
    if (cat === 'video') return { path: `/run/video?model=${enc}`, detail: `${fam} · Video generation` };
    if (cat === 'music') return { path: `/run/compose?model=${enc}`, detail: `${fam} · Compose` };
    if (cat === 'vocoder') return { path: `/run/vocode?model=${enc}`, detail: `${fam} · Vocode` };
    if (cat === 'embedding') return { path: `/run/embed_train?model=${enc}`, detail: `${fam} · Embeddings` };
    if (cat === 'decision') return { path: `/run/decide?model=${enc}`, detail: `${fam} · Decisions` };
    if (cat === 'adapter') {
      return {
        path: m.base_model
          ? `/inference?model=${encodeURIComponent(m.base_model)}&lora=${enc}`
          : `/run/fuse?lora=${enc}`,
        detail: m.base_model ? `LoRA adapter (${m.base_model})` : 'LoRA adapter',
      };
    }
    return { path: `/inference?model=${enc}`, detail: `${fam} · Chat & Inference` };
  }

  const entries: LaunchEntry[] = $derived.by(() => {
    const actions: LaunchEntry[] = [
      {
        id: 'act:theme',
        label: 'Toggle theme',
        detail: 'Switch between Warm Paper (Light) and Deep Obsidian (Dark)',
        kind: 'action',
        run: () => onToggleTheme?.(),
      },
      {
        id: 'act:refresh-models',
        label: 'Rescan local models',
        detail: 'Refresh Hugging Face cache and custom folders',
        kind: 'action',
        run: () => modelsStore.refresh(),
      },
      {
        id: 'act:doctor',
        label: 'Run diagnostics (Doctor)',
        detail: 'Open Settings diagnostics report',
        kind: 'action',
        path: '/settings#doctor',
      },
    ];

    const navEntries: LaunchEntry[] = SECTIONS.flatMap((section) =>
      section.items.map((item) => ({
        id: `nav:${item.path}`,
        label: item.label,
        detail: item.sublabel ?? section.title,
        path: item.path,
        kind: 'page' as const,
      })),
    );

    const recipeEntries: LaunchEntry[] = (['train', 'grpo', 'preference', 'serve'] as const).flatMap((kind) =>
      recipesFor(kind).map((r) => ({
        id: `recipe:${kind}:${r.id}`,
        label: r.label,
        detail: `${kind} preset · ${r.summary}`,
        path: `/run/${kind}?recipe=${encodeURIComponent(r.id)}`,
        kind: 'recipe' as const,
      })),
    );

    const modelEntries: LaunchEntry[] = modelsStore.models.map((m) => {
      const meta = modelLaunchMeta(m);
      return {
        id: `model:${m.path}`,
        label: m.id,
        detail: meta.detail,
        path: meta.path,
        kind: 'model' as const,
      };
    });

    return [...navEntries, ...actions, ...recipeEntries, ...modelEntries];
  });

  const filtered = $derived.by(() => {
    const q = query.trim();
    if (!q) return entries.slice(0, 16);
    return entries
      .map((entry) => {
        const s =
          fuzzyScore(q, entry.label) * 3 +
          fuzzyScore(q, entry.detail) +
          fuzzyScore(q, entry.kind) * 0.5;
        return { entry, score: s };
      })
      .filter((x) => x.score > 0)
      .sort((a, b) => b.score - a.score)
      .slice(0, 18)
      .map((x) => x.entry);
  });

  $effect(() => {
    if (open) {
      dialog?.showModal();
      selectedIdx = 0;
      queueMicrotask(() => inputEl?.focus());
    } else {
      dialog?.close();
      query = '';
    }
  });

  $effect(() => {
    if (open) {
      document.getElementById('launch-results')?.children[selectedIdx]?.scrollIntoView({ block: 'nearest' });
    }
  });

  function close() {
    open = false;
  }

  async function selectEntry(entry: LaunchEntry) {
    close();
    if (entry.run) await entry.run();
    if (entry.path) await goto(entry.path);
  }

  function onGlobalKeydown(ev: KeyboardEvent) {
    if ((ev.metaKey || ev.ctrlKey) && ev.key.toLowerCase() === 'k') {
      ev.preventDefault();
      open = !open;
      return;
    }
    if (!open || ev.isComposing) return;
    if (ev.key === 'Escape') {
      ev.preventDefault();
      close();
    } else if (ev.key === 'ArrowDown') {
      ev.preventDefault();
      selectedIdx = filtered.length > 0 ? (selectedIdx + 1) % filtered.length : 0;
    } else if (ev.key === 'ArrowUp') {
      ev.preventDefault();
      selectedIdx = filtered.length > 0 ? (selectedIdx - 1 + filtered.length) % filtered.length : 0;
    } else if (ev.key === 'Enter' && ev.target === inputEl && filtered[selectedIdx]) {
      ev.preventDefault();
      void selectEntry(filtered[selectedIdx]);
    }
  }

  onMount(() => {
    window.addEventListener('keydown', onGlobalKeydown);
    (async () => {
      try {
        const { listen } = await import('@tauri-apps/api/event');
        unlistenTray = await listen('open-quick-launcher', () => {
          open = true;
        });
      } catch {
        // Running outside Tauri webview (browser preview)
      }
    })();
  });

  onDestroy(() => {
    window.removeEventListener('keydown', onGlobalKeydown);
    unlistenTray?.();
  });

  function kindBadge(kind: LaunchEntry['kind']): string {
    if (kind === 'model') return 'badge-primary';
    if (kind === 'recipe') return 'badge-accent';
    if (kind === 'action') return 'badge-success';
    return 'badge-neutral';
  }
</script>

<dialog
  bind:this={dialog}
  aria-label="Quick Launcher"
  class="mx-auto mt-20 w-full max-w-xl overflow-hidden rounded-2xl bg-transparent p-0 shadow-2xl backdrop:bg-black/50 backdrop:backdrop-blur-xs"
  oncancel={close}
  closedby="any"
>
  {#if open}
    <div class="w-full overflow-hidden rounded-2xl border border-[var(--paper-border-strong)] bg-[var(--paper-card)] shadow-2xl">
      <div class="flex items-center border-b border-[var(--paper-border)] px-4 py-3">
        <svg class="mr-3 h-4 w-4 text-surface-500 shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24" aria-hidden="true">
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
        </svg>
        <input
          bind:this={inputEl}
          bind:value={query}
          aria-label="Search pages, models, recipes, and actions"
          oninput={() => (selectedIdx = 0)}
          type="text"
          placeholder="Jump to a model, recipe, page, or command…"
          class="w-full bg-transparent text-sm text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)] focus:outline-none"
        />
        <kbd class="ml-2 rounded border border-[var(--paper-border)] bg-[var(--paper-card-muted)] px-1.5 py-0.5 font-mono text-[10px] text-surface-500">ESC</kbd>
      </div>

      <div id="launch-results" class="max-h-96 overflow-y-auto scrollbar-thin p-2 space-y-0.5">
        {#if filtered.length === 0}
          <div class="px-4 py-8 text-center text-sm text-surface-500">
            No matching pages, local models, recipes, or commands
          </div>
        {:else}
          {#each filtered as entry, i (entry.id)}
            <button
              type="button"
              class="flex w-full items-center justify-between rounded-lg px-3 py-2 text-left text-sm transition-colors {i === selectedIdx
                ? 'bg-[var(--teal-soft)] text-[var(--teal-soft-ink)]'
                : 'text-[var(--ink-primary)] hover:bg-[var(--paper-card-muted)]'}"
              onclick={() => void selectEntry(entry)}
              onmouseenter={() => (selectedIdx = i)}
            >
              <div class="min-w-0 pr-3">
                <div class="truncate font-medium">{entry.label}</div>
                <div class="truncate text-xs opacity-70">{entry.detail}</div>
              </div>
              <span class="{kindBadge(entry.kind)} uppercase text-[10px] shrink-0">
                {entry.kind}
              </span>
            </button>
          {/each}
        {/if}
      </div>

      <div class="flex items-center justify-between border-t border-[var(--paper-border)] px-4 py-2 text-[11px] text-surface-500">
        <span>↑↓ navigate · ↵ open · esc close</span>
        {#if !modelsStore.loaded && modelsStore.loading}
          <span role="status">Scanning local models…</span>
        {:else}
          <span>{modelsStore.models.length} local model{modelsStore.models.length === 1 ? '' : 's'}</span>
        {/if}
      </div>
    </div>
  {/if}
</dialog>
