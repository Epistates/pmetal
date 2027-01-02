<script lang="ts">
  import { onMount } from 'svelte';
  import { page } from '$app/state';
  import { downloadsStore, modelsStore } from '#lib/stores.svelte.js';
  import {
    errorMessage,
    getModelFit,
    getModelInfo,
    getTrendingModels,
    pickDirectory,
    searchHubModels,
    verifyModelCheckpoint,
  } from '#lib/api.js';
  import type { CachedModel, HubSearchResult, ModelFitInfo, ModelInfo } from '#lib/api.js';
  import {
    MODEL_CATEGORY_FILTERS,
    capabilityChips,
    chipToneClass,
    matchesCategoryFilter,
    type ModelFilterCategory,
  } from '#lib/capabilities-ui.js';
  import { formatBytes, formatEta, getStatusBadgeClass } from '#lib/utils.js';
  import ConfirmDialog from '#lib/components/ConfirmDialog.svelte';
  import SplitPane from '#lib/components/SplitPane.svelte';
  import VerifyReportCard from '#lib/components/VerifyReportCard.svelte';

  let filter = $state('');
  let categoryFilter = $state<ModelFilterCategory>('all');
  let openedPath = '';
  $effect(() => {
    const path = page.url.searchParams.get('path');
    if (!path || openedPath === path) return;
    const match = modelsStore.models.find((m) => m.path === path);
    if (match) {
      openedPath = path;
      void select(match);
    }
  });

  let verifying = $state(false);
  let verifyReport = $state<Record<string, unknown> | null>(null);
  let verifyError = $state<string | null>(null);

  async function runVerify(path: string) {
    verifying = true;
    verifyError = null;
    verifyReport = null;
    try {
      verifyReport = await verifyModelCheckpoint(path);
    } catch (e) {
      verifyError = errorMessage(e);
    } finally {
      verifying = false;
    }
  }

  const models = $derived(
    modelsStore.models.filter((m) => {
      if (!matchesCategoryFilter(m.profile?.category, m.is_adapter, categoryFilter)) return false;
      const q = filter.trim().toLowerCase();
      if (!q) return true;
      return (
        m.id.toLowerCase().includes(q) ||
        [m.model_type, m.profile?.family, m.path].some((v) => v?.toLowerCase().includes(q))
      );
    }),
  );

  let selected = $state<CachedModel | null>(null);
  let info = $state<ModelInfo | null>(null);
  let fit = $state<ModelFitInfo | null>(null);
  let detailError = $state<string | null>(null);

  async function select(model: CachedModel) {
    selected = model;
    const requestedPath = model.path;
    info = null;
    fit = null;
    detailError = null;
    try {
      const [nextInfo, nextFit] = await Promise.all([
        getModelInfo(model.path),
        getModelFit(model.path).catch(() => null),
      ]);
      if (selected?.path !== requestedPath) return;
      info = nextInfo;
      fit = nextFit;
    } catch (e) {
      if (selected?.path !== requestedPath) return;
      detailError = errorMessage(e);
    }
  }

  let query = $state('');
  let results = $state<HubSearchResult[]>([]);
  let trending = $state<HubSearchResult[]>([]);
  let searching = $state(false);
  let searched = $state(false);
  let searchError = $state<string | null>(null);

  onMount(async () => {
    try {
      trending = await getTrendingModels(8);
    } catch {
      // Offline is quiet until user searches.
    }
  });

  async function search(e: Event) {
    e.preventDefault();
    if (!query.trim()) {
      results = [];
      searched = false;
      return;
    }
    searching = true;
    searchError = null;
    try {
      results = await searchHubModels(query.trim(), 20);
      searched = true;
    } catch (err) {
      searchError = errorMessage(err);
    } finally {
      searching = false;
    }
  }

  const shownHub = $derived(searched ? results : trending);

  let downloadId = $state('');
  let downloadError = $state<string | null>(null);
  const downloaded = $derived(new Set(modelsStore.models.map((m) => m.id)));

  async function download(id: string) {
    downloadError = null;
    try {
      await downloadsStore.startModel(id.trim());
      downloadId = '';
    } catch (e) {
      downloadError = errorMessage(e);
    }
  }

  let folderError = $state<string | null>(null);
  async function addFolder() {
    folderError = null;
    try {
      const path = await pickDirectory('Choose a folder that holds models');
      if (path) await modelsStore.addDirectory(path);
    } catch (e) {
      folderError = errorMessage(e);
    }
  }

  let toDelete = $state<CachedModel | null>(null);
  let deleting = $state(false);
  let deleteError = $state<string | null>(null);
  async function confirmDelete() {
    if (!toDelete) return;
    deleting = true;
    deleteError = null;
    try {
      await modelsStore.delete(toDelete.path);
      if (selected?.path === toDelete.path) selected = null;
      toDelete = null;
    } catch (e) {
      deleteError = errorMessage(e);
    } finally {
      deleting = false;
    }
  }

  const SOURCE = { hf_cache: 'HF Cache', trained: 'Trained', custom: 'Custom Dir' } as const;
  const FIT = {
    fits: ['badge-success', 'Fits'],
    tight: ['badge-warning', 'Tight'],
    too_large: ['badge-danger', 'Too large'],
  } as const;
</script>

<div class="space-y-6">
  <div class="flex flex-wrap items-center justify-between gap-3">
    <div>
      <h1 class="text-3xl font-semibold">Models</h1>
      <p class="mt-1">
        {#if !modelsStore.loaded && modelsStore.loading}
          Scanning models on this Mac…
        {:else}
          {modelsStore.models.length} local model{modelsStore.models.length === 1 ? '' : 's'} across the Hugging Face cache, trained runs, and custom folders.
        {/if}
      </p>
    </div>
    <div class="flex gap-2">
      <button type="button" class="btn-secondary" onclick={addFolder}>Add folder…</button>
      <button type="button" class="btn-secondary" onclick={() => modelsStore.refresh()} disabled={modelsStore.loading}>
        {modelsStore.loading ? 'Scanning…' : 'Rescan'}
      </button>
    </div>
  </div>

  {#if folderError || modelsStore.error}
    <p role="alert" class="text-sm text-rose-700 dark:text-rose-400">{folderError ?? modelsStore.error}</p>
  {/if}

  {#if downloadsStore.items.length > 0}
    <section class="card overflow-hidden" aria-label="Downloads">
      <div class="card-header flex items-center justify-between">
        <h2 class="font-semibold">Downloads</h2>
        <button type="button" class="btn-ghost btn-sm" onclick={() => downloadsStore.clearFinished()}>Clear finished</button>
      </div>
      <ul class="divide-y divide-[var(--paper-border)]">
        {#each downloadsStore.items as d (d.id)}
          <li class="px-5 py-3">
            <div class="flex items-center justify-between gap-3">
              <span class="min-w-0 truncate text-sm font-medium">{d.model_id}</span>
              <span class="flex items-center gap-2">
                <span class={getStatusBadgeClass(d.state)}>{d.state}</span>
                {#if d.state === 'queued' || d.state === 'downloading'}
                  <button type="button" class="btn-ghost btn-sm" onclick={() => downloadsStore.cancel(d.id)}>Cancel</button>
                {/if}
              </span>
            </div>
            {#if d.state === 'downloading' && d.total_bytes > 0}
              <div class="progress-bar mt-2" role="progressbar" aria-label={`Downloading ${d.model_id}`} aria-valuemin="0" aria-valuemax="100" aria-valuenow={Math.round((d.bytes_done / d.total_bytes) * 100)}>
                <div class="progress-bar-fill" style={`width: ${(d.bytes_done / d.total_bytes) * 100}%`}></div>
              </div>
              <p class="mt-1 text-xs font-mono text-surface-500">
                {formatBytes(d.bytes_done)} of {formatBytes(d.total_bytes)}
                {#if d.bytes_per_sec} · {formatBytes(d.bytes_per_sec)}/s{/if}
                {#if d.eta_seconds} · {formatEta(d.eta_seconds)} left{/if}
              </p>
            {:else if d.state === 'failed'}
              <p role="alert" class="mt-1 text-xs text-rose-700 dark:text-rose-400">{d.error}</p>
            {:else if d.state === 'completed' && d.path}
              <p class="mt-1 text-xs font-mono text-surface-500 break-all">Saved to {d.path}</p>
            {/if}
          </li>
        {/each}
      </ul>
    </section>
  {/if}

  <SplitPane initialPercent={56} minPercent={36} maxPercent={72} persistKey="pmetal.split.models" label="Resize model list and details">
    {#snippet primary()}
      <section class="card overflow-hidden" aria-label="Models on this Mac">
        <div class="card-header space-y-3">
          <label for="model-filter" class="sr-only">Filter models</label>
          <input id="model-filter" class="input" type="search" placeholder="Filter by name, family, or path…" bind:value={filter} />
          <div class="flex flex-wrap gap-1.5" role="group" aria-label="Category filter">
            {#each MODEL_CATEGORY_FILTERS as cat (cat.id)}
              <button
                type="button"
                aria-pressed={categoryFilter === cat.id}
                class="rounded-full px-2.5 py-0.5 text-xs font-medium border transition-colors {categoryFilter === cat.id
                  ? 'border-[var(--teal-ring)] bg-[var(--teal-soft)] text-[var(--teal-soft-ink)]'
                  : 'border-[var(--paper-border)] text-surface-500 hover:text-[var(--ink-primary)]'}"
                onclick={() => (categoryFilter = cat.id)}
              >
                {cat.label}
              </button>
            {/each}
          </div>
        </div>
        {#if (modelsStore.loading || !modelsStore.loaded) && modelsStore.models.length === 0}
          <div class="flex items-center gap-2.5 p-6 text-surface-500" role="status">
            <div class="w-4 h-4 border-2 border-teal-500 border-t-transparent rounded-full animate-spin"></div>
            <span>Scanning local models…</span>
          </div>
        {:else if modelsStore.models.length === 0}
          <div class="p-8 text-center text-surface-500">
            <p class="font-medium text-[var(--ink-primary)]">No models yet.</p>
            <p class="mt-1 text-sm">Add a local folder or download a model from Hugging Face.</p>
          </div>
        {:else if models.length === 0}
          <p class="p-6 text-sm text-surface-500">No model matches the current filter.</p>
        {:else}
          <ul class="divide-y divide-[var(--paper-border)]">
            {#each models as model (model.path)}
              {const chips = $derived(capabilityChips(model.profile).slice(0, 4))}
              <li>
                <button
                  type="button"
                  class={selected?.path === model.path
                    ? 'flex w-full items-start justify-between gap-3 px-5 py-3.5 text-left bg-[var(--teal-soft)]'
                    : 'flex w-full items-start justify-between gap-3 px-5 py-3.5 text-left hover:bg-[var(--paper-card-muted)]/60'}
                  aria-current={selected?.path === model.path ? 'true' : undefined}
                  onclick={() => {
                    verifyReport = null;
                    verifyError = null;
                    void select(model);
                  }}
                >
                  <div class="min-w-0 space-y-1">
                    <span class="block truncate text-sm font-semibold">{model.id}</span>
                    <span class="block text-xs text-surface-500 font-mono">
                      {model.size_formatted} · {model.profile?.family ?? (model.is_adapter ? 'LoRA adapter' : model.model_type)}
                      {#if model.base_model} · base {model.base_model.split('/').pop()}{/if}
                    </span>
                    {#if chips.length > 0}
                      <div class="flex flex-wrap gap-1 pt-0.5">
                        {#each chips as chip (chip.label)}
                          <span class="{chipToneClass(chip.tone)} text-[10px]" title={chip.title}>{chip.label}</span>
                        {/each}
                      </div>
                    {/if}
                  </div>
                  <div class="flex flex-col items-end gap-1 shrink-0">
                    <span class="badge-neutral text-[10px]">{SOURCE[model.source]}</span>
                    {#if model.is_adapter}<span class="badge-primary text-[10px]">Adapter</span>{/if}
                  </div>
                </button>
              </li>
            {/each}
          </ul>
        {/if}
      </section>
    {/snippet}

    {#snippet secondary()}
      <div class="space-y-5">
        {#if selected}
          {const selectedChips = $derived(capabilityChips(selected.profile))}
          <section class="card" aria-label="Model details">
            <div class="card-header space-y-2">
              <h2 class="font-semibold break-all">{selected.id}</h2>
              {#if selectedChips.length > 0}
                <div class="flex flex-wrap gap-1">
                  {#each selectedChips as chip (chip.label)}
                    <span class={chipToneClass(chip.tone)} title={chip.title}>{chip.label}</span>
                  {/each}
                </div>
              {/if}
            </div>
            <div class="card-body space-y-3 text-sm">
              {#if detailError}<p role="alert" class="text-rose-700 dark:text-rose-400">{detailError}</p>{/if}
              <dl class="grid grid-cols-2 gap-2 text-xs">
                <dt class="text-surface-500">Size</dt><dd class="font-mono">{selected.size_formatted}</dd>
                {#if selected.is_adapter}<dt class="text-surface-500">Kind</dt><dd>LoRA Adapter</dd>{/if}
                {#if selected.base_model}<dt class="text-surface-500">Base model</dt><dd class="break-all font-mono">{selected.base_model}</dd>{/if}
                {#if info?.model_type}<dt class="text-surface-500">Architecture</dt><dd class="font-mono">{info.model_type}</dd>{/if}
                {#if info?.num_layers}<dt class="text-surface-500">Layers</dt><dd class="font-mono">{info.num_layers}</dd>{/if}
                {#if info?.hidden_size}<dt class="text-surface-500">Hidden size</dt><dd class="font-mono">{info.hidden_size}</dd>{/if}
                {#if info?.context_length}<dt class="text-surface-500">Context</dt><dd class="font-mono">{info.context_length.toLocaleString()}</dd>{/if}
              </dl>
              <p class="break-all font-mono text-[11px] text-surface-500">{selected.path}</p>
              {#if fit?.unsupported}
                <p class="text-xs text-rose-700 dark:text-rose-400" role="alert">PMetal cannot run this model: {fit.unsupported}</p>
              {/if}
              {#if fit}
                <div class="flex flex-wrap gap-2">
                  <span class={FIT[fit.training_fit][0]}>Training: {FIT[fit.training_fit][1]}</span>
                  <span class={FIT[fit.inference_fit][0]}>Inference: {FIT[fit.inference_fit][1]}</span>
                </div>
                <p class="text-xs text-surface-500">
                  ~{fit.inference_memory_gb.toFixed(1)} GB infer · ~{fit.training_memory_gb.toFixed(1)} GB train of
                  {fit.available_memory_gb.toFixed(0)} GB avail{fit.estimated_tps ? ` · ~${fit.estimated_tps.toFixed(0)} tok/s` : ''}.
                </p>
              {/if}

              <div class="flex flex-wrap gap-2 pt-2">
                {#if selected.profile?.category === 'refused'}
                  <span class="text-xs text-rose-700 dark:text-rose-400">
                    {selected.profile.unsupported_reason ?? 'Unsupported architecture family'}
                  </span>
                {:else if selected.is_adapter}
                  {#if selected.base_model}
                    <a class="btn-primary btn-sm" href={`/inference?model=${encodeURIComponent(selected.base_model)}&lora=${encodeURIComponent(selected.path)}`}>Chat with adapter</a>
                  {/if}
                  <a class="btn-secondary btn-sm" href={`/run/fuse?lora=${encodeURIComponent(selected.path)}${selected.base_model ? `&model=${encodeURIComponent(selected.base_model)}` : ''}`}>Fuse</a>
                {:else if selected.profile?.category === 'tts'}
                  <a class="btn-primary btn-sm" href={`/run/speak?model=${encodeURIComponent(selected.reference)}`}>Speak</a>
                  <a class="btn-secondary btn-sm" href={`/run/serve?tts_model=${encodeURIComponent(selected.reference)}`}>Serve TTS</a>
                {:else if selected.profile?.category === 'asr'}
                  <a class="btn-primary btn-sm" href={`/run/transcribe?model=${encodeURIComponent(selected.reference)}`}>Transcribe</a>
                  <a class="btn-secondary btn-sm" href={`/run/serve?stt_model=${encodeURIComponent(selected.reference)}`}>Serve ASR</a>
                {:else if selected.profile?.category === 'image_gen'}
                  <a class="btn-primary btn-sm" href={`/run/image?model=${encodeURIComponent(selected.reference)}`}>Generate Image</a>
                {:else if selected.profile?.category === 'video'}
                  <a class="btn-primary btn-sm" href={`/run/video?model=${encodeURIComponent(selected.reference)}`}>Generate Video</a>
                {:else if selected.profile?.category === 'embedding'}
                  <a class="btn-primary btn-sm" href={`/run/embed_train?model=${encodeURIComponent(selected.reference)}`}>Train Embeddings</a>
                {:else}
                  <a class="btn-primary btn-sm" href={`/run/train?model=${encodeURIComponent(selected.reference)}`}>Fine-tune</a>
                  <a class="btn-secondary btn-sm" href={`/inference?model=${encodeURIComponent(selected.reference)}`}>Chat</a>
                  <a class="btn-secondary btn-sm" href={`/run/serve?model=${encodeURIComponent(selected.reference)}`}>Serve</a>
                  {#if !selected.profile || selected.profile.capabilities.gguf_export}
                    <a class="btn-secondary btn-sm" href={`/run/quantize?model=${encodeURIComponent(selected.reference)}`}>Quantize</a>
                  {/if}
                  <a class="btn-secondary btn-sm" href={`/run/eval?model=${encodeURIComponent(selected.reference)}`}>Eval</a>
                {/if}
                <button type="button" class="btn-secondary btn-sm" disabled={verifying} onclick={() => selected && runVerify(selected.path)}>
                  {verifying ? 'Verifying…' : 'Verify'}
                </button>
                <button type="button" class="btn-danger btn-sm ml-auto" onclick={() => (toDelete = selected)}>Delete…</button>
              </div>

              {#if verifyError}
                <p role="alert" class="text-xs text-rose-700 dark:text-rose-400">{verifyError}</p>
              {/if}
              {#if verifyReport}
                <VerifyReportCard report={verifyReport} />
              {/if}
            </div>
          </section>
        {/if}

        <section class="card" aria-label="Hugging Face">
          <div class="card-header"><h2 class="font-semibold">Hugging Face</h2></div>
          <div class="card-body space-y-4">
            <form class="flex gap-2" onsubmit={search}>
              <label for="hub-query" class="sr-only">Search models</label>
              <input id="hub-query" class="input" type="search" placeholder="Search models…" bind:value={query} />
              <button type="submit" class="btn-primary shrink-0" disabled={searching}>{searching ? 'Searching…' : 'Search'}</button>
            </form>
            {#if searchError}<p role="alert" class="text-sm text-rose-700 dark:text-rose-400">{searchError}</p>{/if}
            <p class="section-title">{searched ? `Results for “${query}”` : 'Trending'}</p>
            {#if shownHub.length === 0 && !searching}
              <p class="text-sm text-surface-500">{searched ? 'Nothing found.' : 'Search to find a model.'}</p>
            {/if}
            <ul class="space-y-2">
              {#each shownHub as result (result.id)}
                <li class="flex items-center justify-between gap-2 rounded-lg border border-[var(--paper-border)] bg-[var(--paper-card-muted)]/50 p-3">
                  <div class="min-w-0">
                    <p class="truncate text-sm font-medium">{result.id}</p>
                    <p class="text-xs font-mono text-surface-500">
                      {result.downloads_formatted} downloads{result.params_b ? ` · ${result.params_b.toFixed(1)}B` : ''}{result.size_bytes ? ` · ${formatBytes(result.size_bytes)}` : ''}
                    </p>
                    <p class="mt-1 flex gap-1">
                      {#if result.fit}<span class={FIT[result.fit][0]}>{FIT[result.fit][1]}</span>{/if}
                      {#if result.is_gated}<span class="badge-warning">Gated</span>{/if}
                    </p>
                  </div>
                  {#if downloaded.has(result.id)}
                    <span class="badge-success shrink-0">Downloaded</span>
                  {:else}
                    <button type="button" class="btn-secondary btn-sm shrink-0" onclick={() => download(result.id)}>Download</button>
                  {/if}
                </li>
              {/each}
            </ul>

            <form class="space-y-1" onsubmit={(e) => { e.preventDefault(); download(downloadId); }}>
              <label for="download-id" class="label">Download by repository ID</label>
              <div class="flex gap-2">
                <input id="download-id" class="input font-mono text-xs" placeholder="owner/name" bind:value={downloadId} autocomplete="off" autocapitalize="off" spellcheck="false" />
                <button type="submit" class="btn-secondary shrink-0" disabled={!downloadId.trim()}>Download</button>
              </div>
            </form>
            {#if downloadError}<p role="alert" class="text-sm text-rose-700 dark:text-rose-400">{downloadError}</p>{/if}
          </div>
        </section>
      </div>
    {/snippet}
  </SplitPane>
</div>

<ConfirmDialog
  open={toDelete !== null}
  title={`Delete ${toDelete?.id ?? ''}?`}
  confirmLabel="Delete"
  danger
  busy={deleting}
  error={deleteError}
  onconfirm={confirmDelete}
  oncancel={() => {
    toDelete = null;
    deleteError = null;
  }}
>
  <p>
    This removes {toDelete?.size_formatted} from disk and cannot be undone.
    {#if toDelete?.source === 'hf_cache'}It can be downloaded again.{/if}
  </p>
  <p class="break-all font-mono text-xs">{toDelete?.path}</p>
</ConfirmDialog>
