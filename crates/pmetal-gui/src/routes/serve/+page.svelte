<script lang="ts">
  import { errorMessage, probeLocalServe, type LocalServeResponse } from '#lib/api.js';
  import { jobsStore } from '#lib/jobs.svelte.js';
  import { getStatusBadgeClass, stateLabel } from '#lib/utils.js';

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
  let lastSyncedUrl = '';
  $effect(() => {
    const url = runningServe?.serve?.url;
    if (url && url !== lastSyncedUrl) {
      lastSyncedUrl = url;
      port = parsePort(url);
    }
  });

  let probePath = $state('/v1/models');
  let probeMethod = $state<'GET' | 'POST'>('GET');
  let probeBody = $state('');
  let probing = $state(false);
  let probeError = $state<string | null>(null);
  let response = $state<LocalServeResponse | null>(null);
  let copied = $state<string | null>(null);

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
        body: method === 'POST' ? (body || '{}') : null,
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

  async function copyCurl(name: string, cmd: string) {
    await navigator.clipboard.writeText(cmd);
    copied = name;
    setTimeout(() => {
      if (copied === name) copied = null;
    }, 1500);
  }
</script>

<div class="space-y-6">
  <div class="flex flex-wrap items-center justify-between gap-3">
    <div>
      <h1 class="text-2xl font-bold text-surface-900 dark:text-surface-100">Servers</h1>
      <p class="text-surface-500 dark:text-surface-400 mt-1">
        Manage local servers and test API endpoints.
      </p>
    </div>
    <a href="/run/serve" class="btn-primary">New server</a>
  </div>

  <section class="card" aria-label="Managed server jobs">
    <div class="card-header flex items-center justify-between">
      <h2 class="font-semibold">Managed Servers</h2>
      <span class="text-xs text-surface-500">{serveJobs.length} total</span>
    </div>
    {#if jobsStore.error}
      <p role="alert" class="card-body text-sm">{jobsStore.error} <button class="btn-secondary btn-sm" onclick={() => jobsStore.refresh()}>Retry</button></p>
    {:else if !jobsStore.loaded}
      <p role="status" class="card-body text-sm">Checking servers…</p>
    {:else if serveJobs.length === 0}
      <div class="p-6 text-sm text-surface-500">
        No server instances launched in this session yet.
        <a href="/run/serve" class="underline ml-1">Launch a server</a> to start serving local models.
      </div>
    {:else}
      <ul class="divide-y divide-surface-200 dark:divide-surface-700">
        {#each serveJobs as job (job.id)}
          <li class="flex flex-wrap items-center justify-between gap-3 px-6 py-4">
            <div class="min-w-0">
              <div class="flex items-center gap-2">
                <span class="font-medium text-surface-900 dark:text-surface-100 truncate">
                  {job.title || job.label}
                </span>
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
                    void runProbe('/health', 'GET', '');
                  }}
                >
                  Inspect port {parsePort(job.serve.url)}
                </button>
              {/if}
              <a href={`/jobs?id=${encodeURIComponent(job.id)}`} class="btn-ghost btn-sm">View logs</a>
              {#if job.state === 'running'}
                <button type="button" class="btn-danger btn-sm" onclick={() => void jobsStore.stop(job.id)}>
                  Stop
                </button>
              {/if}
            </div>
          </li>
        {/each}
      </ul>
    {/if}
  </section>

  <section class="card" aria-label="Endpoint inspector">
    <div class="card-header flex flex-wrap items-center justify-between gap-3">
      <h2 class="font-semibold">Endpoint inspector</h2>
      <div class="flex flex-wrap gap-1.5">
        <button type="button" class="btn-secondary btn-sm" disabled={probing} onclick={() => runProbe('/health', 'GET', '')}>/health</button>
        <button type="button" class="btn-secondary btn-sm" disabled={probing} onclick={() => runProbe('/v1/models', 'GET', '')}>/v1/models</button>
        <button type="button" class="btn-secondary btn-sm" disabled={probing} onclick={() => runProbe('/api/tags', 'GET', '')}>/api/tags</button>
        <button type="button" class="btn-secondary btn-sm" disabled={probing} onclick={() => runProbe('/v1/adapters', 'GET', '')}>/v1/adapters</button>
        <button type="button" class="btn-secondary btn-sm" disabled={probing} onclick={() => runProbe('/metrics', 'GET', '')}>/metrics</button>
        <button type="button" class="btn-ghost btn-sm" onclick={loadChatTest}>Chat POST preset</button>
      </div>
    </div>
    <div class="card-body space-y-4">
      <div class="grid grid-cols-1 md:grid-cols-6 gap-3">
        <div>
          <label class="label text-xs" for="serve-port">Localhost Port</label>
          <input id="serve-port" type="number" min="1" max="65535" class="input text-sm" bind:value={port} />
        </div>
        <div>
          <label class="label text-xs" for="serve-method">Method</label>
          <select id="serve-method" class="input text-sm" bind:value={probeMethod}>
            <option value="GET">GET</option>
            <option value="POST">POST</option>
          </select>
        </div>
        <div class="md:col-span-3">
          <label class="label text-xs" for="serve-path">Endpoint Path</label>
          <input id="serve-path" type="text" class="input text-sm font-mono" bind:value={probePath} />
        </div>
        <div class="flex items-end">
          <button type="button" class="btn-primary w-full" disabled={probing} onclick={() => runProbe()}>
            {probing ? 'Probing…' : 'Send Request'}
          </button>
        </div>
      </div>

      {#if probeMethod === 'POST'}
        <div>
          <label class="label text-xs" for="serve-body">JSON Request Body</label>
          <textarea id="serve-body" rows="5" class="input font-mono text-xs" bind:value={probeBody}></textarea>
        </div>
      {/if}

      {#if probeError}
        <p role="alert" class="text-sm text-red-600 dark:text-red-400">{probeError}</p>
      {/if}

      {#if response}
        <div class="space-y-2">
          <div class="flex items-center gap-2 text-xs">
            <span class={response.status < 400 ? 'badge-success' : 'badge-danger'}>
              HTTP {response.status}
            </span>
            <span class="font-mono text-surface-500">{response.content_type || 'text/plain'}</span>
          </div>
          <pre class="max-h-80 overflow-auto rounded-lg bg-surface-900 p-3 font-mono text-xs text-surface-100 whitespace-pre-wrap">{response.body}</pre>
        </div>
      {/if}

      <div class="rounded-lg border border-surface-200 dark:border-surface-700 bg-surface-50/70 dark:bg-surface-900/40 p-3 space-y-2 text-xs">
        <div class="flex items-center justify-between">
          <span class="font-semibold text-surface-700 dark:text-surface-200">Quick cURL snippets</span>
          <button
            type="button"
            class="btn-ghost btn-sm"
            onclick={() =>
              copyCurl(
                'openai',
                `curl http://127.0.0.1:${port}/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Hello"}]}'`,
              )}
          >
            {copied === 'openai' ? 'Copied!' : 'Copy OpenAI cURL'}
          </button>
        </div>
        <pre class="overflow-x-auto font-mono text-[11px] text-surface-600 dark:text-surface-300">curl http://127.0.0.1:{port}/v1/chat/completions -H 'Content-Type: application/json' -d '{"{"}"messages":[{"{"}"role":"user","content":"Hello"{"}"}]{"}"}'</pre>
      </div>
    </div>
  </section>
</div>
