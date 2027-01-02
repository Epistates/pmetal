<script lang="ts">
  import { configStore, deviceStore, modelsStore } from '#lib/stores.svelte.js';
  import { errorMessage } from '#lib/api.js';
  import type { Theme } from '#lib/api.js';
  import { formatBytes } from '#lib/utils.js';
  import { toastStore } from '#lib/toast.svelte.js';
  import ConfirmDialog from '#lib/components/ConfirmDialog.svelte';
  import MemoryTelemetry from '#lib/components/MemoryTelemetry.svelte';
  import DoctorPanel from '#lib/components/DoctorPanel.svelte';

  const config = $derived(configStore.config);
  const device = $derived(deviceStore.info);

  let tokenInput = $state('');
  let tokenBusy = $state(false);
  let tokenMessage = $state<{ kind: 'ok' | 'error'; text: string } | null>(null);
  let confirmRemove = $state(false);

  let defaultModel = $state('');
  let defaultsFor: string | null = null;
  let saveMessage = $state<{ kind: 'ok' | 'error'; text: string } | null>(null);

  $effect(() => {
    if (config && defaultsFor === null) {
      defaultsFor = config.default_model ?? '';
      defaultModel = defaultsFor;
    }
  });

  const themes: { value: Theme; label: string; description: string }[] = [
    { value: 'light', label: 'Warm Paper', description: 'Ivory canvas, stone hairlines, deep teal' },
    { value: 'dark', label: 'Deep Obsidian', description: 'Carbon canvas, subtle layers, luminous teal' },
    { value: 'system', label: 'System', description: 'Match macOS appearance automatically' },
  ];

  async function setTheme(theme: Theme) {
    saveMessage = null;
    try {
      await configStore.save({ theme });
      toastStore.success(`Theme set to ${themes.find((t) => t.value === theme)?.label ?? theme}`);
    } catch (e) {
      saveMessage = { kind: 'error', text: errorMessage(e) };
    }
  }

  async function saveDefaultModel(e: Event) {
    e.preventDefault();
    saveMessage = null;
    try {
      await configStore.save({ default_model: defaultModel });
      saveMessage = { kind: 'ok', text: 'Saved default model.' };
    } catch (err) {
      saveMessage = { kind: 'error', text: errorMessage(err) };
    }
  }

  async function saveToken(e: Event) {
    e.preventDefault();
    tokenBusy = true;
    tokenMessage = null;
    try {
      await configStore.setToken(tokenInput);
      tokenInput = '';
      tokenMessage = { kind: 'ok', text: 'Saved in the macOS Keychain.' };
      toastStore.success('Hugging Face token saved to Keychain');
    } catch (err) {
      tokenMessage = { kind: 'error', text: errorMessage(err) };
    } finally {
      tokenBusy = false;
    }
  }

  async function removeToken() {
    tokenBusy = true;
    try {
      await configStore.clearToken();
      confirmRemove = false;
      tokenMessage = { kind: 'ok', text: 'Removed from the Keychain.' };
    } catch (err) {
      tokenMessage = { kind: 'error', text: errorMessage(err) };
    } finally {
      tokenBusy = false;
    }
  }

  async function removeDirectory(path: string) {
    try {
      await modelsStore.removeDirectory(path);
    } catch (e) {
      saveMessage = { kind: 'error', text: errorMessage(e) };
    }
  }
</script>

<div class="space-y-6 max-w-3xl">
  <div>
    <h1 class="text-3xl font-semibold">Settings</h1>
    <p class="mt-1">Appearance, Keychain credentials, storage paths, diagnostics, and hardware telemetry.</p>
  </div>

  {#if !config}
    {#if configStore.error}
      <div role="alert" class="card card-body flex items-center justify-between gap-3">
        <span>{configStore.error}</span>
        <button type="button" class="btn-secondary btn-sm" onclick={() => configStore.load()}>Retry</button>
      </div>
    {:else}
      <p role="status" class="text-surface-500">Loading preferences…</p>
    {/if}
  {:else}
    {#each config.notes as note}
      <div class="rounded-xl border border-amber-300 bg-amber-50 p-4 text-sm text-amber-900 dark:border-amber-700 dark:bg-amber-950/40 dark:text-amber-200" role="alert">
        {note}
      </div>
    {/each}

    {#if saveMessage}
      <p role={saveMessage.kind === 'error' ? 'alert' : 'status'} class={saveMessage.kind === 'error' ? 'text-sm text-rose-700 dark:text-rose-400' : 'text-sm text-emerald-700 dark:text-emerald-400'}>
        {saveMessage.text}
      </p>
    {/if}

    <section class="card" aria-labelledby="appearance">
      <div class="card-header"><h2 id="appearance" class="font-semibold">Appearance</h2></div>
      <div class="card-body">
        <div class="grid grid-cols-1 sm:grid-cols-3 gap-3" role="radiogroup" aria-label="Theme">
          {#each themes as theme (theme.value)}
            <button
              type="button"
              role="radio"
              aria-checked={config.theme === theme.value}
              class="rounded-xl border p-3.5 text-left transition-colors {config.theme === theme.value
                ? 'border-[var(--teal-ring)] bg-[var(--teal-soft)]'
                : 'border-[var(--paper-border)] hover:border-[var(--paper-border-strong)]'}"
              onclick={() => setTheme(theme.value)}
            >
              <span aria-hidden="true" class="theme-preview {theme.value}"><span></span></span>
              <span class="block text-sm font-semibold">{theme.label}</span>
              <span class="block text-xs text-surface-500 mt-0.5">{theme.description}</span>
            </button>
          {/each}
        </div>
      </div>
    </section>

    <section class="card" aria-labelledby="hf">
      <div class="card-header"><h2 id="hf" class="font-semibold">Hugging Face Keychain</h2></div>
      <form class="card-body space-y-4" onsubmit={saveToken}>
        <div>
          <label for="hf-token" class="label">Access token</label>
          <div class="flex gap-2">
            <input
              id="hf-token"
              class="input font-mono text-xs"
              type="password"
              autocomplete="off"
              autocapitalize="off"
              spellcheck="false"
              placeholder={config.hf_token_set ? 'Token saved in Keychain. Paste to replace…' : 'hf_…'}
              bind:value={tokenInput}
              aria-describedby="hf-token-help"
            />
            <button type="submit" class="btn-primary shrink-0" disabled={tokenBusy || !tokenInput.trim()}>Save</button>
            {#if config.hf_token_set}
              <button type="button" class="btn-secondary shrink-0" disabled={tokenBusy} onclick={() => (confirmRemove = true)}>Remove</button>
            {/if}
          </div>
          <p id="hf-token-help" class="mt-1.5 text-xs text-surface-500">
            Stored strictly in the macOS Keychain for gated models and datasets — never written to disk.
            {#if config.hf_token_set}<span class="badge-success ml-1">Saved</span>{/if}
          </p>
          {#if tokenMessage}
            <p role={tokenMessage.kind === 'error' ? 'alert' : 'status'} class="mt-1 text-xs {tokenMessage.kind === 'error' ? 'text-rose-700 dark:text-rose-400' : 'text-emerald-700 dark:text-emerald-400'}">
              {tokenMessage.text}
            </p>
          {/if}
        </div>
        <dl class="text-xs">
          <dt class="text-surface-500">Model cache</dt>
          <dd class="break-all font-mono mt-0.5">{config.hf_cache_dir}</dd>
        </dl>
      </form>
    </section>

    <section class="card" aria-labelledby="models">
      <div class="card-header"><h2 id="models" class="font-semibold">Models and output</h2></div>
      <div class="card-body space-y-4">
        <form onsubmit={saveDefaultModel}>
          <label for="default-model" class="label">Default model</label>
          <div class="flex gap-2">
            <input id="default-model" class="input font-mono text-xs" placeholder="Qwen/Qwen3-0.6B" bind:value={defaultModel} />
            <button type="submit" class="btn-secondary shrink-0">Save</button>
          </div>
        </form>
        <dl class="text-xs">
          <dt class="text-surface-500">Jobs write to</dt>
          <dd class="break-all font-mono mt-0.5">{config.output_dir}</dd>
        </dl>
        <div>
          <p class="text-xs text-surface-500">Extra model folders</p>
          {#if config.custom_model_dirs.length === 0}
            <p class="text-xs text-surface-500 mt-0.5">None. Add one on the Models page.</p>
          {:else}
            <ul class="mt-1 space-y-1">
              {#each config.custom_model_dirs as dir}
                <li class="flex items-center justify-between gap-2 text-xs font-mono">
                  <span class="break-all">{dir}</span>
                  <button type="button" class="btn-ghost btn-sm shrink-0" onclick={() => removeDirectory(dir)}>Remove</button>
                </li>
              {/each}
            </ul>
          {/if}
        </div>
      </div>
    </section>

    <section class="card" aria-labelledby="cli">
      <div class="card-header flex items-center justify-between">
        <h2 id="cli" class="font-semibold">Command-line tool</h2>
        {#if config.binary_info?.source}
          <span class="badge-neutral text-[10.5px]">{config.binary_info.source.replace('_', ' ')}</span>
        {/if}
      </div>
      <div class="card-body text-sm space-y-2">
        {#if config.pmetal_binary}
          <p>Jobs run <code class="font-mono text-xs break-all">{config.pmetal_binary}</code>.</p>
          {#if config.binary_info}
            <div class="flex flex-wrap items-center gap-2 text-xs text-surface-500 font-mono">
              <span>v{config.binary_info.version ?? 'unknown'} (expected {config.binary_info.expected_version})</span>
              {#if config.binary_info.subcommands.length > 0}
                <span>· {config.binary_info.subcommands.length} subcommands</span>
              {/if}
            </div>
            {#if config.binary_info.warning}
              <p class="rounded-lg border border-amber-300 bg-amber-50 p-2.5 text-xs text-amber-900 dark:border-amber-700 dark:bg-amber-950/40 dark:text-amber-200" role="alert">
                {config.binary_info.warning}
              </p>
            {/if}
          {/if}
        {:else}
          <p class="text-rose-700 dark:text-rose-400" role="alert">{config.pmetal_binary_error}</p>
        {/if}
      </div>
    </section>

    <DoctorPanel />

    <MemoryTelemetry />

    <section class="card" aria-labelledby="about">
      <div class="card-header"><h2 id="about" class="font-semibold">About this Mac</h2></div>
      <div class="card-body">
        {#if device}
          <dl class="grid grid-cols-2 gap-4 text-xs">
            <div><dt class="text-surface-500">PMetal</dt><dd class="font-semibold font-mono mt-0.5">v{device.version}</dd></div>
            <div><dt class="text-surface-500">Chip</dt><dd class="font-semibold mt-0.5">{device.gpu_name}{device.chip_tier ? ` (${device.chip_tier})` : ''}</dd></div>
            <div><dt class="text-surface-500">Memory</dt><dd class="font-semibold font-mono mt-0.5">{device.total_memory_formatted} ({device.available_memory_formatted} free)</dd></div>
            <div><dt class="text-surface-500">Neural Engine</dt><dd class="font-semibold mt-0.5">{device.has_ane ? `Yes${device.ane_cores ? ` (${device.ane_cores} cores)` : ''}` : 'No'}</dd></div>
            <div><dt class="text-surface-500">Metal / Accelerators</dt><dd class="font-semibold mt-0.5">{device.has_metal4 ? 'Metal 4 (MPP)' : 'Metal 3'}{device.has_nax ? ' · NAX' : ''}{device.has_dynamic_caching ? ' · Dynamic Caching' : ''}</dd></div>
            <div><dt class="text-surface-500">Distributed / RDMA</dt><dd class="font-semibold mt-0.5">{device.rdma_status}</dd></div>
            {#if device.recommended_working_set_bytes}
              <div><dt class="text-surface-500">GPU working set</dt><dd class="font-semibold font-mono mt-0.5">{formatBytes(device.recommended_working_set_bytes)}{device.memory_bandwidth_gbps ? ` · ${device.memory_bandwidth_gbps.toFixed(0)} GB/s` : ''}</dd></div>
            {/if}
          </dl>
        {:else}
          <p class="text-sm text-surface-500" role="status">{deviceStore.error ?? 'Detecting…'}</p>
        {/if}
      </div>
    </section>
  {/if}
</div>

<ConfirmDialog
  open={confirmRemove}
  title="Remove the saved token?"
  confirmLabel="Remove"
  danger
  busy={tokenBusy}
  onconfirm={removeToken}
  oncancel={() => (confirmRemove = false)}
>
  <p>Private and gated downloads stop working until you save a token again.</p>
</ConfirmDialog>

<style>
  .theme-preview {
    display: block;
    background: #fffdf9;
    border: 1px solid #dfd7c8;
    border-left: 30px solid #f1ece3;
    border-radius: 7px;
    padding: 10px;
    margin-bottom: 10px;
  }
  .theme-preview.dark {
    background: #141a1a;
    border-color: #242d2c;
    border-left-color: #0a0d0d;
  }
  .theme-preview.system {
    background: linear-gradient(120deg, #fffdf9 50%, #141a1a 50%);
    border-left-color: #0f766e;
  }
  .theme-preview span {
    display: block;
    width: 38%;
    height: 5px;
    background: #0f766e;
    border-radius: 4px;
    box-shadow: 0 9px rgba(15, 118, 110, 0.25);
    margin-bottom: 11px;
  }
  .theme-preview.dark span {
    background: #2dd4bf;
    box-shadow: 0 9px rgba(45, 212, 191, 0.28);
  }
</style>
