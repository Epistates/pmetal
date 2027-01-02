<script lang="ts">
  import { onDestroy } from 'svelte';
  import {
    errorMessage,
    getServeMetrics,
    probeLocalServe,
    type LocalServeResponse,
    type ServeMetricsResponse,
  } from '#lib/api.js';
  import { jobsStore } from '#lib/jobs.svelte.js';
  import { toastStore } from '#lib/toast.svelte.js';
  import { getStatusBadgeClass, stateLabel } from '#lib/utils.js';
  import ServeMetricsPanel from '#lib/components/ServeMetricsPanel.svelte';

  const serveJobs = $derived(jobsStore.of('serve'));
  const runningServe = $derived(serveJobs.find((j) => j.state === 'running' && j.serve));

  function parsePort(url: string | undefined): number {
    if (!url) return 8080;
    try {
      const parsed = new URL(url);
      if (parsed.port) return Number(parsed.port);
    } catch {
      const m = /:(\d+)/.exec(url);
      if (m) return Number(m[1]);
    }
    return 8080;
  }

  let port = $state(8080);
  let apiKey = $state('');
  let lastSyncedUrl = '';
  $effect(() => {
    const url = runningServe?.serve?.url;
    if (url && url !== lastSyncedUrl) {
      lastSyncedUrl = url;
      port = parsePort(url);
    }
  });

  // Live /v1/metrics polling
  let metricsData = $state<ServeMetricsResponse | null>(null);
  let metricsLoading = $state(false);
  let metricsError = $state<string | null>(null);
  let autoPoll = $state(true);
  let pollMs = $state(3000);
  let pollTimer: ReturnType<typeof setInterval> | null = null;

  async function refreshMetrics() {
    if (metricsLoading) return;
    metricsLoading = true;
    metricsError = null;
    try {
      metricsData = await getServeMetrics({ port, apiKey: apiKey || null });
    } catch (e) {
      metricsError = errorMessage(e);
    } finally {
      metricsLoading = false;
    }
  }

  $effect(() => {
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
    const shouldPoll = autoPoll && Boolean(runningServe);
    const interval = pollMs;
    if (shouldPoll && typeof setInterval !== 'undefined') {
      void refreshMetrics();
      pollTimer = setInterval(() => void refreshMetrics(), interval);
    }
  });

  onDestroy(() => {
    if (pollTimer) clearInterval(pollTimer);
  });

  // Interactive endpoint inspector
  let probePath = $state('/v1/models');
  let probeMethod = $state<'GET' | 'POST'>('GET');
  let probeBody = $state('');
  let probing = $state(false);
  let probeError = $state<string | null>(null);
  let response = $state<LocalServeResponse | null>(null);

  async function runProbe(path = probePath, method: 'GET' | 'POST' = probeMethod, body = probeBody) {
    if (probing) return;
    probing = true;
    probeError = null;
    probePath = path;
    probeMethod = method;
    if (body) probeBody = body;
    try {
      response = await probeLocalServe({
        port,
        path,
        method,
        body: method === 'POST' ? body || '{}' : null,
      });
    } catch (e) {
      probeError = errorMessage(e);
      response = null;
    } finally {
      probing = false;
    }
  }

  function loadChatTest() {
    probePath = '/v1/chat/completions';
    probeMethod = 'POST';
    probeBody = JSON.stringify(
      {
        messages: [{ role: 'user', content: 'Say hello in one short sentence.' }],
        max_tokens: 64,
        temperature: 0.7,
      },
      null,
      2,
    );
  }

  async function copyCurl() {
    const cmd = `curl http://127.0.0.1:${port}/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Hello"}]}'`;
    await navigator.clipboard.writeText(cmd);
    toastStore.success('Copied OpenAI cURL snippet');
  }
</script>

<div class="space-y-6">
  <div class="flex flex-wrap items-center justify-between gap-3">
    <div>
      <h1 class="text-3xl font-semibold">Servers</h1>
      <p class="mt-1">Live serving telemetry, continuous batching health, and API endpoint inspection.</p>
    </div>
    <a href="/run/serve" class="btn-primary">New server</a>
  </div>

  <section class="card" aria-label="Managed server jobs">
    <div class="card-header flex items-center justify-between">
      <h2 class="font-semibold">Managed Servers</h2>
      <span class="text-xs font-mono text-surface-500">{serveJobs.length} total</span>
    </div>
    {#if jobsStore.error}
      <p role="alert" class="card-body text-sm">
        {jobsStore.error}
        <button type="button" class="btn-secondary btn-sm ml-2" onclick={() => jobsStore.refresh()}>Retry</button>
      </p>
    {:else if !jobsStore.loaded}
      <p role="status" class="card-body text-sm text-surface-500">Checking servers…</p>
    {:else if serveJobs.length === 0}
      <div class="p-6 text-sm text-surface-500">
        No server instances launched in this session yet.
        <a href="/run/serve" class="underline text-[var(--teal-soft-ink)] ml-1">Launch a server</a> to start serving local models.
      </div>
    {:else}
      <ul class="divide-y divide-[var(--paper-border)]">
        {#each serveJobs as job (job.id)}
          <li class="flex flex-wrap items-center justify-between gap-3 px-5 py-4">
            <div class="min-w-0">
              <div class="flex items-center gap-2">
                <span class="font-medium truncate">{job.title || job.label}</span>
                <span class={getStatusBadgeClass(job.state)}>{stateLabel(job.state)}</span>
              </div>
              <p class="text-xs font-mono text-surface-500 mt-1 break-all">
                {job.serve?.url ?? 'Initializing…'}
                {job.serve?.reachable ? ' · reachable' : ''}
              </p>
            </div>
            <div class="flex items-center gap-2">
              {#if job.serve?.url}
                <button
                  type="button"
                  class="btn-secondary btn-sm"
                  onclick={() => {
                    port = parsePort(job.serve?.url);
                    void refreshMetrics();
                    void runProbe('/health', 'GET', '');
                  }}
                >
                  Inspect :{parsePort(job.serve.url)}
                </button>
              {/if}
              <a href={`/jobs?id=${encodeURIComponent(job.id)}`} class="btn-ghost btn-sm">Logs</a>
              {#if job.state === 'running'}
                <button type="button" class="btn-danger btn-sm" onclick={() => void jobsStore.stop(job.id)}>Stop</button>
              {/if}
            </div>
          </li>
        {/each}
      </ul>
    {/if}
  </section>

  <!-- Live /v1/metrics Telemetry Dashboard -->
  <section class="card" aria-label="Live server telemetry">
    <div class="card-header flex flex-wrap items-center justify-between gap-3">
      <div class="flex items-center gap-2">
        <h2 class="font-semibold">Live Telemetry (<code class="font-mono text-xs">/v1/metrics</code>)</h2>
        {#if autoPoll && runningServe}
          <span class="badge-success">
            <span class="size-1.5 rounded-full bg-emerald-500 animate-pulse" aria-hidden="true"></span>
            Polling
          </span>
        {/if}
      </div>
      <div class="flex flex-wrap items-center gap-2 text-xs">
        <label for="metrics-api-key" class="sr-only">Optional API key</label>
        <input
          id="metrics-api-key"
          type="password"
          class="input py-1 text-xs w-36"
          placeholder="API key (opt)"
          bind:value={apiKey}
        />
        <select class="input py-1 text-xs w-20" aria-label="Polling interval" bind:value={pollMs}>
          <option value={2000}>2s</option>
          <option value={5000}>5s</option>
          <option value={10000}>10s</option>
        </select>
        <button type="button" class="btn-ghost btn-sm" onclick={() => (autoPoll = !autoPoll)}>
          {autoPoll ? 'Pause' : 'Auto'}
        </button>
        <button type="button" class="btn-secondary btn-sm" disabled={metricsLoading} onclick={() => void refreshMetrics()}>
          {metricsLoading ? 'Polling…' : 'Refresh'}
        </button>
      </div>
    </div>
    <div class="card-body">
      <ServeMetricsPanel data={metricsData} loading={metricsLoading} error={metricsError} />
    </div>
  </section>

  <!-- Endpoint Inspector -->
  <section class="card" aria-label="Endpoint inspector">
    <div class="card-header flex flex-wrap items-center justify-between gap-3">
      <h2 class="font-semibold">Endpoint inspector</h2>
      <div class="flex flex-wrap gap-1.5">
        {#each ['/health', '/v1/models', '/v1/metrics', '/api/tags', '/v1/adapters', '/metrics'] as ep (ep)}
          <button type="button" class="btn-secondary btn-sm font-mono" disabled={probing} onclick={() => runProbe(ep, 'GET', '')}>
            {ep}
          </button>
        {/each}
        <button type="button" class="btn-ghost btn-sm" onclick={loadChatTest}>Chat POST</button>
      </div>
    </div>
    <div class="card-body space-y-4">
      <div class="grid grid-cols-1 md:grid-cols-6 gap-3">
        <div>
          <label class="label" for="serve-port">Port</label>
          <input id="serve-port" type="number" min="1" max="65535" class="input text-sm font-mono" bind:value={port} />
        </div>
        <div>
          <label class="label" for="serve-method">Method</label>
          <select id="serve-method" class="input text-sm" bind:value={probeMethod}>
            <option value="GET">GET</option>
            <option value="POST">POST</option>
          </select>
        </div>
        <div class="md:col-span-3">
          <label class="label" for="serve-path">Endpoint Path</label>
          <input id="serve-path" type="text" class="input text-sm font-mono" bind:value={probePath} />
        </div>
        <div class="flex items-end">
          <button type="button" class="btn-primary w-full" disabled={probing} onclick={() => runProbe()}>
            {probing ? 'Sending…' : 'Send'}
          </button>
        </div>
      </div>

      {#if probeMethod === 'POST'}
        <div>
          <label class="label" for="serve-body">JSON Request Body</label>
          <textarea id="serve-body" rows="5" class="input font-mono text-xs" bind:value={probeBody}></textarea>
        </div>
      {/if}

      {#if probeError}
        <p role="alert" class="text-sm text-rose-700 dark:text-rose-400">{probeError}</p>
      {/if}

      {#if response}
        <div class="space-y-2">
          <div class="flex items-center gap-2 text-xs">
            <span class={response.status < 400 ? 'badge-success' : 'badge-danger'}>HTTP {response.status}</span>
            <span class="font-mono text-surface-500">{response.content_type || 'text/plain'}</span>
          </div>
          <pre class="max-h-72 overflow-auto rounded-lg bg-[#141919] p-3 font-mono text-xs text-[#e8e6e0] whitespace-pre-wrap">{response.body}</pre>
        </div>
      {/if}

      <div class="rounded-lg border border-[var(--paper-border)] bg-[var(--paper-card-muted)]/60 p-3 space-y-2 text-xs">
        <div class="flex items-center justify-between">
          <span class="font-semibold">Quick cURL snippet</span>
          <button type="button" class="btn-ghost btn-sm" onclick={() => void copyCurl()}>Copy cURL</button>
        </div>
        <pre class="overflow-x-auto font-mono text-[11px] text-surface-500">curl http://127.0.0.1:{port}/v1/chat/completions -H 'Content-Type: application/json' -d '{"{"}"messages":[{"{"}"role":"user","content":"Hello"{"}"}]{"}"}'</pre>
      </div>
    </div>
  </section>
</div>
