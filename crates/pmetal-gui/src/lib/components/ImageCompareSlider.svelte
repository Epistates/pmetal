<script lang="ts">
  import { errorMessage, readImagePreview, type ImagePreview } from '#lib/api.js';

  interface Props {
    beforePath: string;
    afterPath: string;
  }

  let { beforePath, afterPath }: Props = $props();

  let splitPercent = $state(50);
  let before = $state<ImagePreview | null>(null);
  let after = $state<ImagePreview | null>(null);
  let loadError = $state<string | null>(null);
  let loading = $state(false);
  let dragging = $state(false);
  let containerEl = $state<HTMLDivElement | null>(null);

  function formatBytes(bytes: number): string {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  $effect(() => {
    const bPath = beforePath.trim();
    const aPath = afterPath.trim();
    if (!bPath || !aPath) {
      before = null;
      after = null;
      loadError = null;
      return;
    }

    let cancelled = false;
    loading = true;
    loadError = null;

    Promise.all([readImagePreview(bPath), readImagePreview(aPath)])
      .then(([bRes, aRes]) => {
        if (cancelled) return;
        before = bRes;
        after = aRes;
      })
      .catch((err) => {
        if (cancelled) return;
        before = null;
        after = null;
        loadError = errorMessage(err);
      })
      .finally(() => {
        if (!cancelled) loading = false;
      });

    return () => {
      cancelled = true;
    };
  });

  function updateSplitFromPointer(clientX: number) {
    if (!containerEl) return;
    const rect = containerEl.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    splitPercent = Math.max(0, Math.min(100, Math.round(pct)));
  }

  function onPointerDown(e: PointerEvent) {
    dragging = true;
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    updateSplitFromPointer(e.clientX);
  }

  function onPointerMove(e: PointerEvent) {
    if (dragging) updateSplitFromPointer(e.clientX);
  }

  function onPointerUp(e: PointerEvent) {
    dragging = false;
    try {
      (e.currentTarget as HTMLElement).releasePointerCapture(e.pointerId);
    } catch {
      // Ignore if pointer capture was already released.
    }
  }
</script>

<div class="card">
  <div class="card-body space-y-3">
    <div class="flex flex-wrap items-center justify-between gap-2">
      <h2 class="text-sm font-semibold text-surface-900 dark:text-surface-100">
        Before / After Comparison
      </h2>
      {#if before && after}
        <span class="text-xs text-surface-500 tabular-nums">
          {before.filename} ({formatBytes(before.size_bytes)}) → {after.filename} ({formatBytes(after.size_bytes)})
        </span>
      {/if}
    </div>

    {#if loading}
      <div class="flex items-center gap-2 py-8 justify-center text-sm text-surface-500">
        <div class="w-4 h-4 border-2 border-accent-500 border-t-transparent rounded-full animate-spin"></div>
        Loading preview…
      </div>
    {:else if loadError}
      <p class="text-xs text-surface-500 dark:text-surface-400">
        Preview unavailable: {loadError}
      </p>
    {:else if before && after}
      <div
        bind:this={containerEl}
        class="relative w-full overflow-hidden rounded-lg border border-surface-200 dark:border-surface-700 bg-surface-100 dark:bg-surface-900 select-none cursor-ew-resize"
        onpointerdown={onPointerDown}
        onpointermove={onPointerMove}
        onpointerup={onPointerUp}
        role="group"
        aria-label="Interactive before and after image comparison"
      >
        <img
          src={after.data_url}
          alt={`After (${after.filename})`}
          class="block w-full h-auto max-h-[540px] object-contain pointer-events-none"
          draggable="false"
        />

        <div
          class="absolute inset-0 pointer-events-none"
          style={`clip-path: inset(0 ${100 - splitPercent}% 0 0);`}
        >
          <img
            src={before.data_url}
            alt={`Before (${before.filename})`}
            class="block w-full h-full object-contain pointer-events-none"
            draggable="false"
          />
        </div>

        <div
          class="absolute inset-y-0 w-0.5 bg-white/90 shadow-[0_0_6px_rgba(0,0,0,0.65)] pointer-events-none"
          style={`left: ${splitPercent}%;`}
        >
          <div class="absolute top-1/2 -translate-x-1/2 -translate-y-1/2 w-6 h-6 rounded-full bg-white text-surface-900 shadow flex items-center justify-center text-[10px] font-bold">
            ↔
          </div>
        </div>

        <span class="absolute top-2 left-2 rounded bg-black/65 px-2 py-0.5 text-[11px] font-medium text-white pointer-events-none">
          Before
        </span>
        <span class="absolute top-2 right-2 rounded bg-black/65 px-2 py-0.5 text-[11px] font-medium text-white pointer-events-none">
          After
        </span>
      </div>

      <div class="flex items-center gap-3">
        <span class="text-xs text-surface-500">Before</span>
        <input
          type="range"
          min="0"
          max="100"
          bind:value={splitPercent}
          aria-label="Before and after split position"
          class="flex-1 accent-primary-600"
        />
        <span class="text-xs text-surface-500">After</span>
      </div>
    {/if}
  </div>
</div>
