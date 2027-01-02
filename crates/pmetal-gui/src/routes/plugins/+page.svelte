<script lang="ts">
  import { onMount } from 'svelte';
  import {
    errorMessage,
    getMcpClientSnippet,
    listMcpConfigs,
    listNativePlugins,
    type McpClientSnippetResponse,
  } from '#lib/api.js';
  import { toastStore } from '#lib/toast.svelte.js';
  import DoctorPanel from '#lib/components/DoctorPanel.svelte';

  let loading = $state(false);
  let pluginError = $state<string | null>(null);
  let mcpError = $state<string | null>(null);
  let snippetError = $state<string | null>(null);

  let pluginsData = $state<{ directory: string | null; output: string } | null>(null);
  let mcpData = $state<{
    path: string;
    exists: boolean;
    servers: Array<{ name: string; command?: string; args?: string[]; env_keys?: string[] }>;
  } | null>(null);
  let snippetData = $state<McpClientSnippetResponse | null>(null);
  let selectedClientId = $state('');

  const activeClient = $derived(
    snippetData?.clients.find((c) => c.id === selectedClientId) ?? snippetData?.clients[0] ?? null,
  );

  const pluginCards = $derived.by(() => {
    const raw = pluginsData?.output?.trim();
    if (!raw) return [] as Array<{ name: string; detail: string }>;
    try {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) {
        return parsed.map((p, i) => {
          const obj = (p && typeof p === 'object' ? p : { name: String(p) }) as Record<string, unknown>;
          return {
            name: String(obj.name ?? obj.id ?? `Plugin ${i + 1}`),
            detail: String(obj.version ?? obj.path ?? obj.description ?? ''),
          };
        });
      }
    } catch {
      // Parse human-readable lines cleanly.
    }
    return raw
      .split('\n')
      .map((l) => l.trim())
      .filter(Boolean)
      .map((line) => {
        const [name, ...rest] = line.split(/[:—–-]\s+/);
        return { name: name || line, detail: rest.join(' · ') };
      });
  });

  async function refreshAll() {
    loading = true;
    pluginError = null;
    mcpError = null;
    snippetError = null;
    const [native, mcp, snippets] = await Promise.allSettled([
      listNativePlugins(),
      listMcpConfigs(),
      getMcpClientSnippet(),
    ]);
    if (native.status === 'fulfilled') pluginsData = native.value;
    else pluginError = errorMessage(native.reason);
    if (mcp.status === 'fulfilled') mcpData = mcp.value;
    else mcpError = errorMessage(mcp.reason);
    if (snippets.status === 'fulfilled') {
      snippetData = snippets.value;
      if (!selectedClientId && snippets.value.clients.length > 0) {
        selectedClientId = snippets.value.clients[0].id;
      }
    } else {
      snippetError = errorMessage(snippets.reason);
    }
    loading = false;
  }

  async function copySnippet(text: string, label: string) {
    await navigator.clipboard.writeText(text);
    toastStore.success(`Copied ${label} config`);
  }

  onMount(() => {
    void refreshAll();
  });
</script>

<div class="space-y-6">
  <div class="flex flex-wrap items-center justify-between gap-3">
    <div>
      <h1 class="text-3xl font-semibold">Plugins &amp; MCP</h1>
      <p class="mt-1">Manage native PMetal C-ABI plugins, external MCP servers, and ready-to-copy client snippets.</p>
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
          <p class="text-[11px] font-mono text-surface-500 mt-0.5 break-all">{pluginsData.directory}</p>
        {/if}
      </div>
      <div class="card-body">
        {#if pluginError}
          <p role="alert" class="text-sm text-rose-700 dark:text-rose-400">{pluginError}</p>
        {:else if pluginCards.length === 0}
          <p class="text-sm text-surface-500">{loading ? 'Scanning native plugins directory…' : 'No native plugins installed.'}</p>
        {:else}
          <div class="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
            {#each pluginCards as plugin (plugin.name)}
              <div class="rounded-lg border border-[var(--paper-border)] bg-[var(--paper-card-muted)]/60 p-3">
                <p class="text-sm font-semibold truncate">{plugin.name}</p>
                {#if plugin.detail}
                  <p class="text-xs font-mono text-surface-500 mt-0.5 break-all">{plugin.detail}</p>
                {/if}
              </div>
            {/each}
          </div>
        {/if}
      </div>
    </section>

    <section class="card" aria-label="External MCP servers">
      <div class="card-header">
        <h2 class="font-semibold">Configured MCP servers</h2>
        {#if mcpData}
          <p class="text-[11px] font-mono text-surface-500 mt-0.5 break-all">{mcpData.path}</p>
        {/if}
      </div>
      <div class="card-body space-y-3">
        {#if mcpError}
          <p role="alert" class="text-sm text-rose-700 dark:text-rose-400">{mcpError}</p>
        {:else if mcpData}
          {#if !mcpData.exists}
            <p class="text-sm text-surface-500">
              No MCP config file found at <code class="font-mono text-xs">{mcpData.path}</code> yet.
            </p>
          {:else if mcpData.servers.length === 0}
            <p class="text-sm text-surface-500">Config file exists, with no MCP servers declared.</p>
          {:else}
            <ul class="space-y-2.5">
              {#each mcpData.servers as srv (srv.name)}
                <li class="rounded-lg border border-[var(--paper-border)] bg-[var(--paper-card-muted)]/50 p-3 space-y-1">
                  <p class="font-semibold text-sm">{srv.name}</p>
                  {#if srv.command}
                    <p class="font-mono text-xs text-surface-500 break-all">
                      {srv.command}{srv.args?.length ? ` ${srv.args.join(' ')}` : ''}
                    </p>
                  {/if}
                  {#if srv.env_keys?.length}
                    <div class="flex flex-wrap gap-1 pt-1">
                      {#each srv.env_keys as key (key)}
                        <span class="badge-neutral font-mono text-[10px]">{key}</span>
                      {/each}
                    </div>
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

  <!-- Copyable MCP Client Config Snippets -->
  <section class="card" aria-label="MCP client configuration snippets">
    <div class="card-header flex flex-wrap items-center justify-between gap-2">
      <div>
        <h2 class="font-semibold">PMetal MCP Client Snippets</h2>
        {#if snippetData?.binary_path}
          <p class="text-[11px] font-mono text-surface-500 mt-0.5 break-all">{snippetData.binary_path}</p>
        {/if}
      </div>
      {#if snippetData?.clients.length}
        <div class="flex flex-wrap gap-1" role="tablist" aria-label="MCP clients">
          {#each snippetData.clients as client (client.id)}
            <button
              type="button"
              role="tab"
              aria-selected={activeClient?.id === client.id}
              class={activeClient?.id === client.id ? 'btn-primary btn-sm' : 'btn-secondary btn-sm'}
              onclick={() => (selectedClientId = client.id)}
            >
              {client.label}
            </button>
          {/each}
        </div>
      {/if}
    </div>
    <div class="card-body space-y-3">
      {#if snippetError}
        <p role="alert" class="text-sm text-rose-700 dark:text-rose-400">{snippetError}</p>
      {:else if activeClient}
        <div class="flex flex-wrap items-center justify-between gap-2 text-xs">
          <span class="font-mono text-surface-500 break-all">{activeClient.config_path}</span>
          <button
            type="button"
            class="btn-secondary btn-sm"
            onclick={() => void copySnippet(activeClient.snippet, activeClient.label)}
          >
            Copy snippet
          </button>
        </div>
        <pre class="max-h-64 overflow-auto rounded-lg bg-[#141919] p-3 font-mono text-xs text-[#e8e6e0] whitespace-pre">{activeClient.snippet}</pre>
      {:else if loading}
        <p class="text-sm text-surface-500">Generating client snippets…</p>
      {:else}
        <p class="text-sm text-surface-500">No client snippets available.</p>
      {/if}
    </div>
  </section>

  <DoctorPanel />
</div>
