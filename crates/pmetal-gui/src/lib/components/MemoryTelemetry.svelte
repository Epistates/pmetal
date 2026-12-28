<script lang="ts">
  import { onDestroy } from 'svelte';
  import { deviceStore } from '#lib/stores.svelte.js';
  import { formatBytes } from '#lib/utils.js';

  interface Props {
    intervalMs?: number;
    compact?: boolean;
  }

  let { intervalMs = 3000, compact = false }: Props = $props();

  let live = $state(true);
  let stopPoll: (() => void) | null = null;

  function syncPolling(enabled: boolean) {
    if (enabled && !stopPoll) {
      stopPoll = deviceStore.startPolling(intervalMs);
    } else if (!enabled && stopPoll) {
      stopPoll();
      stopPoll = null;
    }
  }

  $effect(() => {
    syncPolling(live);
  });

  onDestroy(() => {
    stopPoll?.();
    stopPoll = null;
  });

  const info = $derived(deviceStore.info);
  const usedBytes = $derived(
    info ? Math.max(0, info.total_memory - info.available_memory) : 0,
  );
  const usedPct = $derived(
    info && info.total_memory > 0
      ? Math.min(100, Math.round((usedBytes / info.total_memory) * 100))
      : 0,
  );
  const gpuPct = $derived(
    info?.recommended_working_set_bytes && info.recommended_working_set_bytes > 0
      ? Math.min(
          100,
          Math.round((info.memory_active_bytes / info.recommended_working_set_bytes) * 100),
        )
      : 0,
  );
</script>

<section class="card" aria-label="Live unified memory and GPU telemetry">
  <div class="card-header flex items-center justify-between gap-2">
    <div class="flex items-center gap-2">
      <h2 class="font-semibold {compact ? 'text-sm' : ''}">Unified memory &amp; GPU</h2>
      {#if live}
        <span class="inline-flex items-center gap-1 rounded-full bg-emerald-500/10 px-2 py-0.5 text-[11px] font-medium text-emerald-700 dark:text-emerald-300">
          <span class="size-1.5 rounded-full bg-emerald-500 animate-pulse" aria-hidden="true"></span>
          Live
        </span>
      {/if}
    </div>
    <div class="flex items-center gap-2">
      <button type="button" class="btn-ghost btn-sm text-xs" onclick={() => (live = !live)}>
        {live ? 'Pause' : 'Resume'}
      </button>
      <button type="button" class="btn-secondary btn-sm text-xs" onclick={() => void deviceStore.refresh()}>
        Refresh
      </button>
    </div>
  </div>
  <div class="card-body space-y-3">
    {#if info}
      <div>
        <div class="flex justify-between text-xs mb-1">
          <span class="text-surface-500">System unified memory</span>
          <span class="font-mono tabular-nums">
            {formatBytes(usedBytes)} / {info.total_memory_formatted} ({usedPct}%)
          </span>
        </div>
        <div
          class="progress-bar"
          role="progressbar"
          aria-label="Unified memory utilization"
          aria-valuemin="0"
          aria-valuemax="100"
          aria-valuenow={usedPct}
        >
          <div
            class="progress-bar-fill {usedPct > 85 ? 'bg-red-500' : usedPct > 70 ? 'bg-amber-500' : ''}"
            style={`width: ${usedPct}%`}
          ></div>
        </div>
      </div>

      {#if info.recommended_working_set_bytes}
        <div>
          <div class="flex justify-between text-xs mb-1">
            <span class="text-surface-500">MLX active vs GPU working set</span>
            <span class="font-mono tabular-nums">
              {formatBytes(info.memory_active_bytes)} / {formatBytes(info.recommended_working_set_bytes)} ({gpuPct}%)
            </span>
          </div>
          <div
            class="progress-bar"
            role="progressbar"
            aria-label="GPU working set utilization"
            aria-valuemin="0"
            aria-valuemax="100"
            aria-valuenow={gpuPct}
          >
            <div class="progress-bar-fill" style={`width: ${gpuPct}%`}></div>
          </div>
        </div>
      {/if}

      <dl class="grid grid-cols-3 gap-3 text-xs pt-1">
        <div>
          <dt class="text-surface-500">Active</dt>
          <dd class="font-mono font-medium">{formatBytes(info.memory_active_bytes)}</dd>
        </div>
        <div>
          <dt class="text-surface-500">Peak</dt>
          <dd class="font-mono font-medium">{formatBytes(info.memory_peak_bytes)}</dd>
        </div>
        <div>
          <dt class="text-surface-500">Cache</dt>
          <dd class="font-mono font-medium">{formatBytes(info.memory_cache_bytes)}</dd>
        </div>
      </dl>
    {:else if deviceStore.error}
      <p role="alert" class="text-xs text-red-600 dark:text-red-400">{deviceStore.error}</p>
    {:else}
      <p role="status" class="text-xs text-surface-500">Reading device telemetry…</p>
    {/if}
  </div>
</section>
