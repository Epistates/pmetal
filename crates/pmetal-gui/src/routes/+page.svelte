<script lang="ts">
  import { modelsStore, deviceStore } from '#lib/stores.svelte.js';
  import { SECTIONS } from '#lib/nav.js';
  import { jobsStore } from '#lib/jobs.svelte.js';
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

  const items = SECTIONS.flatMap(s => s.items);
  const shortcuts = ['/inference', '/run/train', '/run/serve', '/run/bench_gen']
    .map(path => items.find(item => item.path === path)!);
</script>

<div class="space-y-6">
  <section class="machine">
    <svg class="trace" viewBox="0 0 480 220" preserveAspectRatio="none" fill="none" aria-hidden="true">
      {#each Array(31) as _, i}
        <path d={`M0 ${170+i*2} C145 ${174-i*5} 201 ${-95+i*9} 322 ${64+i*4} S460 ${95-i*5} 520 ${30-i*3}`} stroke="currentColor" stroke-width="1"/>
      {/each}
    </svg>
    <div class="relative">
      <div class="flex items-center gap-2 text-xs font-medium text-blue-200">
        <span>Local device</span>
        {#if deviceInfo?.gpu_cores}· {deviceInfo.gpu_cores} GPU cores{/if}
        {#if deviceInfo?.memory_bandwidth_gbps}· {deviceInfo.memory_bandwidth_gbps.toFixed(0)} GB/s{/if}
      </div>
      <h1 class="text-3xl mt-1">{deviceInfo?.gpu_name ?? (deviceStore.error ? 'Device unavailable' : 'Detecting device…')}</h1>
      {#if deviceInfo}
        <div class="flex gap-8 mt-5">
          <div><p>Unified memory</p><strong>{deviceInfo.total_memory_formatted}</strong></div>
          <div><p>Available</p><strong>{deviceInfo.available_memory_formatted}</strong></div>
          <div><p>Model storage</p><strong>{modelsStore.loaded ? formatBytes(totalSize) : '—'}</strong></div>
        </div>
      {:else if deviceStore.error}
        <p>{deviceStore.error}</p>
      {/if}
    </div>
    <button class="absolute top-5 right-5 rounded-lg border border-white/25 bg-slate-900/50 px-3 py-1.5 text-xs hover:bg-slate-900" onclick={() => deviceStore.refresh()}>Refresh device</button>
  </section>
  <nav class="grid grid-cols-4 gap-3" aria-label="Quick actions">
    {#each shortcuts as action}
      <a href={action.path} class="card shortcut">
        <svg width="20" height="20" fill="none" stroke="currentColor" viewBox="0 0 24 24" aria-hidden="true">
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.7" d={action.icon} />
        </svg>
        <strong>{action.label}</strong>
        <span class="text-xs text-surface-500">{action.sublabel}</span>
      </a>
    {/each}
  </nav>

  <WorkflowWizard />

  <MemoryTelemetry compact />

  <div class="grid gap-5 grid-cols-[1.15fr_1fr] items-start">
    <section class="card">
      <div class="card-header flex items-center justify-between">
        <h2 class="font-semibold">Local models {modelsStore.loaded ? '· ' + modelsStore.models.length : ''}</h2>
        <a href="/models" class="text-primary-600 dark:text-primary-400">Manage →</a>
      </div>
      {#if modelsStore.error}
        <div role="alert" class="card-body text-sm">{modelsStore.error} <button class="btn-secondary" onclick={() => modelsStore.refresh()}>Retry</button></div>
      {:else if modelsScanning || !modelsStore.loaded}
        <p role="status" class="card-body text-sm">Scanning local models…</p>
      {:else if !recentModels.length}
        <div class="card-body text-sm">Add a folder or download your first model from the <a class="underline" href="/models">model library</a>.</div>
      {:else}
        {#each recentModels as model (model.path)}
          <a class="model-row" href={'/models?path=' + encodeURIComponent(model.path)}>
            <span class="truncate font-medium" title={model.id}>{model.id.split('/').pop()}</span>
            <span class="text-xs text-surface-500">{model.profile?.family ?? model.model_type}</span>
            <span class="text-xs tabular-nums">{model.size_formatted}</span>
          </a>
        {/each}
      {/if}
    </section>

    <div class="card">
      <div class="card-header flex items-center justify-between">
        <h2 class="text-lg font-semibold text-surface-900 dark:text-surface-100">Jobs · {active.length} active</h2>
        <a href="/jobs" class="text-sm text-primary-600 hover:text-primary-700 dark:text-primary-400">View all</a>
      </div>
      <div class="card-body">
        {#if jobsStore.error}
          <p role="alert">{jobsStore.error} <button class="btn-secondary" onclick={() => jobsStore.refresh()}>Retry</button></p>
        {:else if !jobsStore.loaded}
          <p class="text-surface-500" role="status">Loading…</p>
        {:else if active.length === 0}
          <p class="text-sm font-medium mb-2">{finished} completed · {failed} failed</p>
          <p class="text-sm text-surface-500">
            Nothing is running. Start a <a class="underline" href="/run/train">fine-tune</a>, or
            <a class="underline" href="/run/serve">serve a model</a>.
          </p>
        {:else}
          <ul class="space-y-3">
            {#each active as job (job.id)}
              <li class="p-4 rounded-lg bg-surface-50 dark:bg-surface-700/50">
                <div class="flex items-center justify-between mb-2">
                  <span class="font-medium truncate">{job.label}{job.title ? ` · ${job.title.split('/').pop()}` : ''}</span>
                  <span class={getStatusBadgeClass(job.state)}>{stateLabel(job.state)}</span>
                </div>
                <div class="text-sm text-surface-500 mb-2">
                  {job.phase ?? (job.step !== null ? `Step ${job.step}${job.total_steps ? ` of ${job.total_steps}` : ''}` : 'Starting…')}
                  {#if job.eta_seconds !== null}· about {formatEta(job.eta_seconds)} left{/if}
                </div>
                {#if job.progress !== null}
                  <div class="progress-bar" role="progressbar" aria-label="Progress" aria-valuemin="0" aria-valuemax="100" aria-valuenow={Math.round(job.progress * 100)}>
                    <div class="progress-bar-fill" style={`width: ${job.progress * 100}%`}></div>
                  </div>
                {/if}
                {#if job.loss !== null}
                  <div class="mt-2 flex gap-4 text-xs text-surface-500">
                    <span>Loss {job.loss.toFixed(4)}</span>
                    {#if job.tokens_per_second !== null}<span>{job.tokens_per_second.toFixed(0)} tok/s</span>{/if}
                  </div>
                {/if}
              </li>
            {/each}
          </ul>
        {/if}
      </div>
    </div>

  </div>
  {#if deviceInfo?.is_apple_silicon}
    <details class="card">
      <summary class="px-5 py-3 font-semibold">Hardware details</summary>
      <div class="card-body">
        <dl class="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-6 gap-4 text-sm">
          <div><dt class="text-surface-500">Chip</dt><dd class="font-medium">{deviceInfo.gpu_name}</dd></div>
          <div><dt class="text-surface-500">Tier</dt><dd class="font-medium">{deviceInfo.chip_tier ?? 'Unknown'}</dd></div>
          <div><dt class="text-surface-500">Memory</dt><dd class="font-medium">{deviceInfo.total_memory_formatted}</dd></div>
          <div><dt class="text-surface-500">Available</dt><dd class="font-medium">{deviceInfo.available_memory_formatted}</dd></div>
          {#if deviceInfo.gpu_cores}<div><dt class="text-surface-500">GPU cores</dt><dd class="font-medium">{deviceInfo.gpu_cores}</dd></div>{/if}
          <div>
            <dt class="text-surface-500">Neural Engine</dt>
            <dd class="font-medium">{deviceInfo.has_ane ? `Yes${deviceInfo.ane_cores ? `, ${deviceInfo.ane_cores} cores` : ''}` : 'No'}</dd>
          </div>
          <div>
            <dt class="text-surface-500">Metal 4 / MPP</dt>
            <dd class="font-medium">{deviceInfo.has_metal4 ? 'Enabled' : 'Metal 3'}{deviceInfo.has_nax ? ' · NAX' : ''}</dd>
          </div>
          <div>
            <dt class="text-surface-500">TB5 RDMA</dt>
            <dd class="font-medium truncate" title={deviceInfo.rdma_status}>{deviceInfo.has_rdma ? 'Ready (JACCL)' : 'TCP / Ring'}</dd>
          </div>
          {#if deviceInfo.recommended_working_set_bytes}
            <div>
              <dt class="text-surface-500">GPU working set</dt>
              <dd class="font-medium">{formatBytes(deviceInfo.recommended_working_set_bytes)}</dd>
            </div>
          {/if}
          {#if deviceInfo.gpu_family}
            <div>
              <dt class="text-surface-500">GPU family</dt>
              <dd class="font-medium">{deviceInfo.gpu_family}{deviceInfo.is_ultra_fusion ? ' · UltraFusion' : ''}</dd>
            </div>
          {/if}
        </dl>
      </div>
    </details>
  {/if}
</div>

<style>
  .machine {
    position: relative;
    overflow: hidden;
    padding: 24px 26px;
    border-radius: 14px;
    background: linear-gradient(115deg, #11213d, #163a72 65%, #1555b4);
    color: white;
  }
  .trace { position: absolute; right: 0; top: 0; width: 53%; height: 100%; color: #68b4ff85; mask-image: linear-gradient(to right, transparent, black 25%); }
  .machine p { font-size: 12px; color: #c4dbff; margin-bottom: 3px; }
  .machine strong { font-size: 16px; font-weight: 550; }
  .shortcut { display: grid; gap: 2px; padding: 16px 18px; font-size: 14px; }
  .shortcut svg { margin-bottom: 8px; color: var(--color-primary-500); }
  .shortcut:hover { border-color: var(--color-primary-400); }
  .model-row { display: grid; grid-template-columns: 1fr auto auto; align-items: center; gap: 12px; padding: 14px 20px; font-size: 13px; }
  .model-row + .model-row { border-top: 1px solid var(--color-border); }
  .model-row:hover { color: var(--color-primary-500); }
</style>
