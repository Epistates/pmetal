<script lang="ts">
  import { onMount } from 'svelte';
  import { errorMessage, listMcpConfigs, listNativePlugins } from '#lib/api.js';

  let loading = $state(false);
  let mcpError = $state<string | null>(null);
  let error = $state<string | null>(null);
  let pluginsData = $state<{ directory: string | null; output: string } | null>(null);
  let mcpData = $state<{
    path: string;
    exists: boolean;
    servers: Array<{ name: string; command?: string; args?: string[]; env_keys?: string[] }>;
  } | null>(null);

  async function refreshAll() {
    loading = true;
    error = null;
    mcpError = null;
    const [native, mcp] = await Promise.allSettled([listNativePlugins(), listMcpConfigs()]);
    if (native.status === 'fulfilled') pluginsData = native.value;
    else error = errorMessage(native.reason);
    if (mcp.status === 'fulfilled') mcpData = mcp.value;
    else mcpError = errorMessage(mcp.reason);
    loading = false;
  }

  onMount(() => {
    void refreshAll();
  });
</script>

<div class="space-y-6">
  <div class="flex flex-wrap items-center justify-between gap-3">
    <div>
      <h1 class="text-2xl font-bold text-surface-900 dark:text-surface-100">Plugins &amp; MCP</h1>
      <p class="text-surface-500 dark:text-surface-400 mt-1">
        Inspect native PMetal C-ABI plugins and configured external Model Context Protocol servers.
      </p>
    </div>
    <button type="button" class="btn-secondary" disabled={loading} onclick={refreshAll}>
      {loading ? 'Refreshing…' : 'Refresh'}
    </button>
  </div>

  <div class="grid grid-cols-1 gap-6 lg:grid-cols-2">
    <section class="card" aria-label="Native plugins">
      <div class="card-header">
        <h2 class="font-semibold">Native plugins</h2>
        {#if pluginsData?.directory}
          <p class="text-xs font-mono text-surface-500 mt-0.5 break-all">{pluginsData.directory}</p>
        {/if}
      </div>
      <div class="card-body">
        {#if error}
          <p role="alert" class="text-sm text-red-600 dark:text-red-400">{error}</p>
        {:else if pluginsData && !pluginsData.output.trim()}
          <p class="text-sm text-surface-500">No native plugins installed.</p>
        {:else if pluginsData}
          <pre class="max-h-80 overflow-auto rounded-lg bg-surface-900 p-3 font-mono text-xs text-surface-100 whitespace-pre-wrap">{pluginsData.output}</pre>
        {:else if loading}
          <p class="text-sm text-surface-500">Scanning native plugins directory…</p>
        {/if}
      </div>
    </section>

    <section class="card" aria-label="External MCP servers">
      <div class="card-header">
        <h2 class="font-semibold">MCP servers</h2>
        {#if mcpData}
          <p class="text-xs font-mono text-surface-500 mt-0.5 break-all">{mcpData.path}</p>
        {/if}
      </div>
      <div class="card-body space-y-3">
        {#if mcpError}
          <p role="alert" class="text-sm text-red-600 dark:text-red-400">{mcpError}</p>
        {:else if mcpData}
          {#if !mcpData.exists}
            <p class="text-sm text-surface-500">
              No MCP config file found at <code class="font-mono text-xs">{mcpData.path}</code> yet.
            </p>
          {:else if mcpData.servers.length === 0}
            <p class="text-sm text-surface-500">Config file exists, but no MCP servers are configured.</p>
          {:else}
            <ul class="divide-y divide-surface-200 dark:divide-surface-700">
              {#each mcpData.servers as srv (srv.name)}
                <li class="py-3 space-y-1">
                  <p class="font-medium text-sm text-surface-900 dark:text-surface-100">{srv.name}</p>
                  {#if srv.command}
                    <p class="font-mono text-xs text-surface-600 dark:text-surface-300 break-all">
                      {srv.command}{srv.args?.length ? ` ${srv.args.join(' ')}` : ''}
                    </p>
                  {/if}
                  {#if srv.env_keys?.length}
                    <p class="text-xs text-surface-500">Env keys: {srv.env_keys.join(', ')}</p>
                  {/if}
                </li>
              {/each}
            </ul>
          {/if}
        {:else if loading}
          <p class="text-sm text-surface-500">Reading MCP configuration…</p>
        {/if}
      </div>
    </section>
  </div>
</div>
