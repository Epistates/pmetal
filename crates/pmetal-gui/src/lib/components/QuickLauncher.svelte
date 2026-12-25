<script lang="ts">
  import { onMount, onDestroy } from 'svelte';
  import { goto } from '$app/navigation';
  import { SECTIONS } from '#lib/nav.js';
  import { modelsStore } from '#lib/stores.svelte.js';

  interface LaunchEntry {
    id: string;
    label: string;
    detail: string;
    path: string;
    kind: 'action' | 'model';
  }

  let { open = $bindable(false) }: { open: boolean } = $props();

  let query = $state('');
  let selectedIdx = $state(0);
  let inputEl: HTMLInputElement | undefined = $state();
  let dialog = $state<HTMLDialogElement>();
  let unlistenTray: (() => void) | null = null;

  const entries: LaunchEntry[] = $derived.by(() => {
    const navEntries: LaunchEntry[] = SECTIONS.flatMap((section) =>
      section.items.map((item) => ({
        id: `nav:${item.path}`,
        label: item.label,
        detail: item.sublabel ?? section.title,
        path: item.path,
        kind: 'action' as const,
      })),
    );
    const modelEntries: LaunchEntry[] = modelsStore.models.map((m) => {
      const cat = m.profile?.category ?? 'unknown';
      const encoded = encodeURIComponent(m.reference);
      let path = `/inference?model=${encoded}`;
      let detail = `${m.profile?.family ?? 'Model'} · Chat & Inference`;
      if (cat === 'refused') {
        path = '/models';
        detail = m.profile?.unsupported_reason ?? 'Unsupported architecture family';
      } else if (cat === 'tts') {
        path = `/run/speak?model=${encoded}`;
        detail = `${m.profile?.family ?? 'TTS'} · Speak (Text to speech)`;
      } else if (cat === 'asr') {
        path = `/run/transcribe?model=${encoded}`;
        detail = `${m.profile?.family ?? 'ASR'} · Transcribe (Speech to text)`;
      } else if (cat === 'forced_aligner') {
        path = `/run/transcribe?aligner=${encoded}`;
        detail = `${m.profile?.family ?? 'Aligner'} · Forced word alignment`;
      } else if (cat === 'image_gen') {
        path = `/run/image?model=${encoded}`;
        detail = `${m.profile?.family ?? 'FLUX'} · Image generation`;
      } else if (cat === 'image_sr') {
        path = `/run/upscale?model=${encoded}`;
        detail = `${m.profile?.family ?? 'Super-Res'} · Image upscale`;
      } else if (cat === 'video') {
        path = `/run/video?model=${encoded}`;
        detail = `${m.profile?.family ?? 'Video'} · Video generation`;
      } else if (cat === 'music') {
        path = `/run/compose?model=${encoded}`;
        detail = `${m.profile?.family ?? 'Music'} · Music composition`;
      } else if (cat === 'vocoder') {
        path = `/run/vocode?model=${encoded}`;
        detail = `${m.profile?.family ?? 'Vocoder'} · Mel-to-audio vocoding`;
      } else if (cat === 'embedding') {
        path = `/run/embed_train?model=${encoded}`;
        detail = `${m.profile?.family ?? 'Encoder'} · Embedding training`;
      } else if (cat === 'decision') {
        path = `/run/decide?model=${encoded}`;
        detail = `${m.profile?.family ?? 'Clef'} · Structured decisions`;
      } else if (cat === 'adapter') {
        path = m.base_model
          ? `/inference?model=${encodeURIComponent(m.base_model)}&lora=${encoded}`
          : `/run/fuse?lora=${encoded}`;
        detail = m.base_model ? `LoRA adapter (${m.base_model})` : 'LoRA adapter';
      }
      return {
        id: `model:${m.path}`,
        label: m.id,
        detail,
        path,
        kind: 'model' as const,
      };
    });
    return [...navEntries, ...modelEntries];
  });

  const filtered = $derived.by(() => {
    const q = query.trim().toLowerCase();
    if (!q) return entries.slice(0, 14);
    return entries
      .filter(
        (e) =>
          e.label.toLowerCase().includes(q) ||
          e.detail.toLowerCase().includes(q) ||
          e.path.toLowerCase().includes(q),
      )
      .slice(0, 14);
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
    if (open) document.getElementById('launch-results')?.children[selectedIdx]?.scrollIntoView({ block: 'nearest' });
  });

  function close() {
    open = false;
  }

  async function selectEntry(entry: LaunchEntry) {
    close();
    await goto(entry.path);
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
      selectedIdx =
        filtered.length > 0 ? (selectedIdx - 1 + filtered.length) % filtered.length : 0;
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
        // Running outside Tauri webview (browser dev preview)
      }
    })();
  });

  onDestroy(() => {
    window.removeEventListener('keydown', onGlobalKeydown);
    unlistenTray?.();
  });
</script>

<dialog
  bind:this={dialog}
  aria-label="Quick Launcher"
  class="mx-auto mt-24 w-full max-w-xl overflow-hidden rounded-xl bg-transparent p-0 shadow-2xl backdrop:bg-black/50"
  oncancel={close}
  closedby="any"
>
  {#if open}
    <div class="w-full max-w-xl overflow-hidden rounded-xl border border-surface-200 bg-white shadow-2xl dark:border-surface-700 dark:bg-surface-800">
      <div class="flex items-center border-b border-surface-200 px-4 py-3 dark:border-surface-700">
        <svg class="mr-3 h-5 w-5 text-surface-400" fill="none" stroke="currentColor" viewBox="0 0 24 24" aria-hidden="true">
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
        </svg>
        <input
          bind:this={inputEl}
          bind:value={query}
          aria-label="Search pages and models"
          oninput={() => selectedIdx = 0}
          type="text"
          placeholder="Jump to a model, fine-tuning job, or page…"
          class="w-full bg-transparent text-sm text-surface-900 placeholder-surface-400 focus:outline-none dark:text-surface-100"
        />
        <kbd class="ml-2 rounded bg-surface-100 px-1.5 py-0.5 text-xs text-surface-500 dark:bg-surface-700 dark:text-surface-300">ESC</kbd>
      </div>

      <div id="launch-results" class="max-h-80 overflow-y-auto p-2">
        {#if filtered.length === 0}
          <div class="px-4 py-8 text-center text-sm text-surface-500 dark:text-surface-400">
            No matching pages or local models
          </div>
        {:else}
          {#each filtered as entry, i (entry.id)}
            <button
              type="button"
              class="flex w-full items-center justify-between rounded-lg px-3 py-2 text-left text-sm transition-colors {i === selectedIdx ? 'bg-accent-50 text-accent-700 dark:bg-accent-950/50 dark:text-accent-300' : 'text-surface-700 hover:bg-surface-100 dark:text-surface-200 dark:hover:bg-surface-700/60'}"
              onclick={() => void selectEntry(entry)}
              onmouseenter={() => (selectedIdx = i)}
            >
              <div class="min-w-0 pr-4">
                <div class="truncate font-medium">{entry.label}</div>
                <div class="truncate text-xs opacity-65">{entry.detail}</div>
              </div>
              <span class="flex-shrink-0 rounded bg-surface-100 px-2 py-0.5 text-[11px] uppercase tracking-wider text-surface-500 dark:bg-surface-700 dark:text-surface-300">
                {entry.kind}
              </span>
            </button>
          {/each}
        {/if}
      </div>
      {#if !modelsStore.loaded && modelsStore.loading}
        <div class="border-t border-surface-200 px-4 py-2 text-xs text-surface-500 dark:border-surface-700 dark:text-surface-400" role="status">
          Scanning local models…
        </div>
      {/if}
    </div>
  {/if}
</dialog>
