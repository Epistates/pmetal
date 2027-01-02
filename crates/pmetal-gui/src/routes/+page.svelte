<script lang="ts">
  import { modelsStore, deviceStore, datasetsStore } from '#lib/stores.svelte.js';
  import { SECTIONS } from '#lib/nav.js';
  import { jobsStore } from '#lib/jobs.svelte.js';
  import { capabilityChips, chipToneClass } from '#lib/capabilities-ui.js';
  import { formatBytes, formatEta, getStatusBadgeClass, stateLabel } from '#lib/utils.js';
  import MemoryTelemetry from '#lib/components/MemoryTelemetry.svelte';
  import WorkflowWizard from '#lib/components/WorkflowWizard.svelte';

  const deviceInfo = $derived(deviceStore.info);
  const recentModels = $derived(modelsStore.models.slice(0, 6));
  const modelsScanning = $derived(!modelsStore.loaded && modelsStore.loading);
  const active = $derived(jobsStore.active);
  const finished = $derived(jobsStore.jobs.filter((j) => j.state === 'completed').length);
  const failed = $derived(jobsStore.jobs.filter((j) => j.state === 'failed').length);
  const totalSize = $derived(modelsStore.models.reduce((sum, m) => sum + m.size, 0));

  const items = SECTIONS.flatMap((s) => s.items);
  const shortcuts = ['/inference', '/run/train', '/run/serve', '/run/bench_gen']
    .map((path) => items.find((item) => item.path === path)!)
    .filter(Boolean);

  const capabilities = $derived.by(() => {
    if (!deviceInfo) return [];
    return [
      { label: 'Metal', value: deviceInfo.has_metal4 ? 'Metal 4 (MPP)' : 'Metal 3', ok: true },
      { label: 'Neural Engine', value: deviceInfo.has_ane ? (deviceInfo.ane_cores ? `${deviceInfo.ane_cores} cores` : 'Available') : 'Unavailable', ok: deviceInfo.has_ane },
      { label: 'NAX Matrix', value: deviceInfo.has_nax ? 'Supported' : 'Standard', ok: deviceInfo.has_nax },
      { label: 'TB5 RDMA', value: deviceInfo.has_rdma ? 'JACCL Ready' : 'TCP / Ring', ok: deviceInfo.has_rdma },
      { label: 'Bandwidth', value: deviceInfo.memory_bandwidth_gbps ? `${deviceInfo.memory_bandwidth_gbps.toFixed(0)} GB/s` : '—', ok: Boolean(deviceInfo.memory_bandwidth_gbps) },
      { label: 'Working Set', value: deviceInfo.recommended_working_set_bytes ? formatBytes(deviceInfo.recommended_working_set_bytes) : '—', ok: Boolean(deviceInfo.recommended_working_set_bytes) },
    ];
  });
</script>

<div class="space-y-6">
  <!-- Editorial Hero -->
  <section class="hero">
    <svg class="hero-contour" viewBox="0 0 560 220" preserveAspectRatio="none" fill="none" aria-hidden="true">
      {#each Array(24) as _, i}
        <path
          d={`M0 ${185 + i * 2} C150 ${172 - i * 5} 230 ${-70 + i * 9} 360 ${72 + i * 4} S500 ${110 - i * 5} 590 ${28 - i * 3}`}
          stroke="currentColor"
          stroke-width="1"
        />
      {/each}
    </svg>
    <div class="relative flex flex-wrap items-start justify-between gap-4">
      <div class="space-y-2 max-w-2xl">
        <p class="hero-eyebrow">
          Apple Silicon Studio
          {#if deviceInfo?.gpu_cores} · {deviceInfo.gpu_cores} GPU cores{/if}
          {#if deviceInfo?.gpu_family} · {deviceInfo.gpu_family}{/if}
        </p>
        <h1 class="text-4xl leading-tight font-semibold hero-title">
          {deviceInfo?.gpu_name ?? (deviceStore.error ? 'Device unavailable' : 'Detecting Apple Silicon…')}
        </h1>
        <p class="text-sm hero-sub">
          Train, align, quantize, evaluate, and serve foundation models natively on unified memory.
        </p>
      </div>
      <div class="flex items-center gap-2">
        <a href="/run/train" class="btn-primary btn-sm">New Fine-Tune</a>
        <button type="button" class="btn-secondary btn-sm" onclick={() => deviceStore.refresh()}>
          Refresh
        </button>
      </div>
    </div>

    {#if deviceInfo}
      <div class="relative mt-6 grid grid-cols-2 sm:grid-cols-4 gap-4 border-t border-[var(--paper-border)] pt-4">
        <div>
          <p class="stat-label">Unified Memory</p>
          <p class="text-xl font-semibold font-mono tabular-nums mt-0.5">{deviceInfo.total_memory_formatted}</p>
        </div>
        <div>
          <p class="stat-label">Available</p>
          <p class="text-xl font-semibold font-mono tabular-nums mt-0.5">{deviceInfo.available_memory_formatted}</p>
        </div>
        <div>
          <p class="stat-label">Model Library</p>
          <p class="text-xl font-semibold font-mono tabular-nums mt-0.5">
            {modelsStore.loaded ? `${modelsStore.models.length} · ${formatBytes(totalSize)}` : '—'}
          </p>
        </div>
        <div>
          <p class="stat-label">Datasets Cached</p>
          <p class="text-xl font-semibold font-mono tabular-nums mt-0.5">
            {datasetsStore.loaded ? datasetsStore.cached.length : '—'}
          </p>
        </div>
      </div>
    {:else if deviceStore.error}
      <p class="relative mt-4 text-sm text-rose-700 dark:text-rose-400" role="alert">{deviceStore.error}</p>
    {/if}
  </section>

  <!-- Quick Launch Cards -->
  <nav class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3" aria-label="Quick actions">
    {#each shortcuts as action (action.path)}
      <a href={action.path} class="card shortcut">
        <div class="shortcut-icon" aria-hidden="true">
          <svg width="18" height="18" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.8" d={action.icon} />
          </svg>
        </div>
        <strong class="text-sm font-semibold">{action.label}</strong>
        <span class="text-xs text-surface-500">{action.sublabel}</span>
      </a>
    {/each}
  </nav>

  <!-- Hardware Capability Matrix -->
  {#if capabilities.length > 0}
    <section class="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5" aria-label="Hardware capabilities">
      {#each capabilities as cap (cap.label)}
        <div class="card px-3.5 py-2.5">
          <div class="flex items-center justify-between gap-2">
            <span class="text-[11px] font-medium text-surface-500">{cap.label}</span>
            <span class="size-1.5 rounded-full {cap.ok ? 'bg-emerald-500' : 'bg-surface-400'}" aria-hidden="true"></span>
          </div>
          <p class="text-xs font-semibold font-mono mt-1 truncate" title={cap.value}>{cap.value}</p>
        </div>
      {/each}
    </section>
  {/if}

  <WorkflowWizard />

  <MemoryTelemetry compact />

  <div class="grid gap-5 grid-cols-1 lg:grid-cols-[1.2fr_1fr] items-start">
    <section class="card overflow-hidden">
      <div class="card-header flex items-center justify-between">
        <h2 class="font-semibold">Local models {modelsStore.loaded ? `· ${modelsStore.models.length}` : ''}</h2>
        <a href="/models" class="text-[var(--teal-soft-ink)] hover:underline">Manage →</a>
      </div>
      {#if modelsStore.error}
        <div role="alert" class="card-body text-sm flex items-center justify-between gap-3">
          <span>{modelsStore.error}</span>
          <button type="button" class="btn-secondary btn-sm" onclick={() => modelsStore.refresh()}>Retry</button>
        </div>
      {:else if modelsScanning || !modelsStore.loaded}
        <p role="status" class="card-body text-sm text-surface-500">Scanning local models…</p>
      {:else if !recentModels.length}
        <div class="card-body text-sm text-surface-500">
          Add a folder or download a model from the <a class="underline text-[var(--teal-soft-ink)]" href="/models">model library</a>.
        </div>
      {:else}
        <div>
          {#each recentModels as model (model.path)}
            {const chips = $derived(capabilityChips(model.profile).slice(0, 2))}
            <a class="model-row" href={`/models?path=${encodeURIComponent(model.path)}`}>
              <span class="min-w-0 truncate font-medium" title={model.id}>{model.id.split('/').pop()}</span>
              <span class="hidden sm:flex items-center gap-1">
                {#each chips as chip (chip.label)}
                  <span class="{chipToneClass(chip.tone)} text-[10px]">{chip.label}</span>
                {:else}
                  <span class="text-xs text-surface-500">{model.profile?.family ?? model.model_type}</span>
                {/each}
              </span>
              <span class="text-xs font-mono tabular-nums text-surface-500">{model.size_formatted}</span>
            </a>
          {/each}
        </div>
      {/if}
    </section>

    <section class="card">
      <div class="card-header flex items-center justify-between">
        <h2 class="font-semibold">Recent jobs · {active.length} active</h2>
        <a href="/jobs" class="text-[var(--teal-soft-ink)] hover:underline">View all →</a>
      </div>
      <div class="card-body">
        {#if jobsStore.error}
          <div role="alert" class="text-sm flex items-center justify-between gap-2">
            <span>{jobsStore.error}</span>
            <button type="button" class="btn-secondary btn-sm" onclick={() => jobsStore.refresh()}>Retry</button>
          </div>
        {:else if !jobsStore.loaded}
          <p class="text-sm text-surface-500" role="status">Loading…</p>
        {:else if active.length === 0}
          <p class="text-sm font-medium mb-1.5">{finished} completed · {failed} failed</p>
          <p class="text-sm text-surface-500">
            Nothing is running. Start a <a class="underline text-[var(--teal-soft-ink)]" href="/run/train">fine-tune</a> or
            <a class="underline text-[var(--teal-soft-ink)]" href="/run/serve">serve a model</a>.
          </p>
        {:else}
          <ul class="space-y-3">
            {#each active as job (job.id)}
              <li class="p-3.5 rounded-lg border border-[var(--paper-border)] bg-[var(--paper-card-muted)]/60">
                <div class="flex items-center justify-between gap-2 mb-1.5">
                  <a href={`/jobs?id=${encodeURIComponent(job.id)}`} class="text-sm font-medium truncate hover:underline">
                    {job.label}{job.title ? ` · ${job.title.split('/').pop()}` : ''}
                  </a>
                  <span class={getStatusBadgeClass(job.state)}>{stateLabel(job.state)}</span>
                </div>
                <div class="text-xs text-surface-500 mb-2">
                  {job.phase ?? (job.step !== null ? `Step ${job.step}${job.total_steps ? ` of ${job.total_steps}` : ''}` : 'Starting…')}
                  {#if job.eta_seconds !== null} · {formatEta(job.eta_seconds)} left{/if}
                </div>
                {#if job.progress !== null}
                  <div class="progress-bar h-1.5" role="progressbar" aria-label="Progress" aria-valuemin="0" aria-valuemax="100" aria-valuenow={Math.round(job.progress * 100)}>
                    <div class="progress-bar-fill" style={`width: ${job.progress * 100}%`}></div>
                  </div>
                {/if}
                {#if job.loss !== null}
                  <div class="mt-2 flex gap-4 text-[11px] font-mono text-surface-500 tabular-nums">
                    <span>Loss {job.loss.toFixed(4)}</span>
                    {#if job.tokens_per_second !== null}<span>{job.tokens_per_second.toFixed(0)} tok/s</span>{/if}
                  </div>
                {/if}
              </li>
            {/each}
          </ul>
        {/if}
      </div>
    </section>
  </div>
</div>

<style>
  .hero {
    position: relative;
    overflow: hidden;
    padding: 28px 30px;
    border-radius: 16px;
    background: linear-gradient(125deg, var(--paper-card) 0%, color-mix(in srgb, var(--teal-soft) 55%, var(--paper-card)) 100%);
    border: 1px solid var(--paper-border);
    box-shadow: var(--shadow-card);
  }
  .hero-contour {
    position: absolute;
    right: -2%;
    top: 0;
    width: 58%;
    height: 100%;
    color: color-mix(in srgb, var(--teal-solid) 24%, transparent);
    mask-image: linear-gradient(to right, transparent, black 35%);
    pointer-events: none;
  }
  .hero-eyebrow {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--teal-soft-ink);
  }
  .hero-title {
    color: var(--ink-primary);
  }
  .hero-sub {
    color: var(--ink-secondary);
  }
  .shortcut {
    display: grid;
    gap: 3px;
    padding: 15px 17px;
    transition: border-color 140ms ease, transform 140ms ease;
  }
  .shortcut:hover {
    border-color: var(--teal-ring);
    transform: translateY(-1px);
  }
  .shortcut-icon {
    width: 34px;
    height: 34px;
    border-radius: 9px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: var(--teal-soft);
    color: var(--teal-soft-ink);
    margin-bottom: 6px;
  }
  .model-row {
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto auto;
    align-items: center;
    gap: 12px;
    padding: 13px 20px;
    font-size: 13px;
    transition: background 120ms ease;
  }
  .model-row + .model-row {
    border-top: 1px solid var(--paper-border);
  }
  .model-row:hover {
    background: var(--paper-card-muted);
  }
</style>
