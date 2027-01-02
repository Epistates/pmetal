<script lang="ts">
  import { onMount } from 'svelte';
  import { datasetsStore, downloadsStore } from '#lib/stores.svelte.js';
  import { buildDatasetFromDocuments, errorMessage, pickFile } from '#lib/api.js';
  import type { DatasetRecipeMode, DocIngestReport } from '#lib/api.js';
  import { formatBytes, formatEta, getStatusBadgeClass } from '#lib/utils.js';
  import DatasetWorkbench from '#lib/components/DatasetWorkbench.svelte';

  let localQuery = $state('');
  const localDatasets = $derived(
    datasetsStore.cached.filter((d) =>
      [d.name, d.path].some((v) => v.toLowerCase().includes(localQuery.trim().toLowerCase())),
    ),
  );
  let query = $state('');
  let downloadError = $state<string | null>(null);

  let docPaths = $state<string[]>([]);
  let recipeMode = $state<DatasetRecipeMode>('section_qa');
  let chunkChars = $state(1800);
  let topicHint = $state('');
  let recipeOutput = $state('custom-docs.jsonl');
  let buildingRecipe = $state(false);
  let recipeError = $state<string | null>(null);
  let recipeReport = $state<DocIngestReport | null>(null);

  async function addDocumentFile() {
    recipeError = null;
    try {
      const picked = await pickFile('Select PDF, Markdown, TXT, HTML, DOCX, CSV, or JSON file');
      if (picked && !docPaths.includes(picked)) docPaths = [...docPaths, picked];
    } catch (e) {
      recipeError = errorMessage(e);
    }
  }

  function removeDocumentFile(path: string) {
    docPaths = docPaths.filter((p) => p !== path);
  }

  async function buildRecipe(e: Event) {
    e.preventDefault();
    if (docPaths.length === 0 || buildingRecipe) return;
    buildingRecipe = true;
    recipeError = null;
    recipeReport = null;
    try {
      recipeReport = await buildDatasetFromDocuments({
        inputPaths: docPaths,
        outputPath: recipeOutput.trim() || 'custom-docs.jsonl',
        mode: recipeMode,
        chunkChars,
        topicHint: topicHint.trim() || null,
      });
    } catch (err) {
      recipeError = errorMessage(err);
    } finally {
      buildingRecipe = false;
    }
  }

  const showTrending = $derived(!datasetsStore.searchQuery && datasetsStore.searchResults.length === 0);
  const shown = $derived(showTrending ? datasetsStore.trending : datasetsStore.searchResults);
  const cachedNames = $derived(new Set(datasetsStore.cached.map((d) => d.name)));
  const datasetDownloads = $derived(downloadsStore.items.filter((d) => d.kind === 'dataset'));

  onMount(() => {
    if (!datasetsStore.loaded && !datasetsStore.loading) void datasetsStore.loadCached();
    if (datasetsStore.trending.length === 0) void datasetsStore.loadTrending();
  });

  async function search(e: Event) {
    e.preventDefault();
    await datasetsStore.search(query);
  }

  async function download(id: string) {
    downloadError = null;
    try {
      await downloadsStore.startDataset(id);
    } catch (e) {
      downloadError = errorMessage(e);
    }
  }
</script>

<div class="space-y-6">
  <div>
    <h1 class="text-3xl font-semibold">Datasets</h1>
    <p class="mt-1">
      Browse cached datasets and Hugging Face, ingest local documents into JSONL, and inspect or transform shards.
    </p>
  </div>

  {#if downloadError}<p role="alert" class="text-sm text-rose-700 dark:text-rose-400">{downloadError}</p>{/if}

  {#if datasetDownloads.length > 0}
    <section class="card overflow-hidden" aria-label="Downloads">
      <ul class="divide-y divide-[var(--paper-border)]">
        {#each datasetDownloads as d (d.id)}
          <li class="px-5 py-3">
            <div class="flex items-center justify-between gap-3">
              <span class="truncate text-sm font-medium">{d.model_id}</span>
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
                {formatBytes(d.bytes_done)} of {formatBytes(d.total_bytes)}{#if d.eta_seconds} · {formatEta(d.eta_seconds)} left{/if}
              </p>
            {:else if d.state === 'failed'}
              <p role="alert" class="mt-1 text-xs text-rose-700 dark:text-rose-400">{d.error}</p>
            {/if}
          </li>
        {/each}
      </ul>
    </section>
  {/if}

  <div class="grid grid-cols-1 gap-6 lg:grid-cols-2">
    <section class="card self-start overflow-hidden" aria-label="Datasets on this Mac">
      <div class="card-header flex items-center justify-between gap-2">
        <h2 class="font-semibold">On this Mac</h2>
        <button type="button" class="btn-secondary btn-sm" onclick={() => datasetsStore.refreshCached()} disabled={datasetsStore.loading}>
          {datasetsStore.loading ? 'Scanning…' : 'Rescan'}
        </button>
      </div>
      {#if datasetsStore.cached.length}
        <div class="px-5 pt-4">
          <input class="input" aria-label="Filter local datasets" type="search" placeholder="Filter by name or path…" bind:value={localQuery} />
        </div>
      {/if}
      {#if datasetsStore.loading && datasetsStore.cached.length === 0}
        <div class="flex items-center gap-2.5 p-6 text-surface-500" role="status">
          <div class="w-4 h-4 border-2 border-teal-500 border-t-transparent rounded-full animate-spin"></div>
          <span>Scanning cached datasets…</span>
        </div>
      {:else if datasetsStore.cached.length === 0}
        <p class="p-6 text-sm text-surface-500">
          {datasetsStore.error && !datasetsStore.loaded ? 'Local scan failed. Try Rescan.' : 'Download a dataset from Hugging Face to see it here.'}
        </p>
      {:else}
        <ul class="divide-y divide-[var(--paper-border)] mt-2">
          {#each localDatasets as dataset (dataset.path)}
            <li class="px-5 py-3 flex items-start justify-between gap-3">
              <div class="min-w-0">
                <p class="text-sm font-medium break-all">{dataset.name}</p>
                <p class="text-xs font-mono text-surface-500 break-all mt-0.5">{dataset.path}</p>
              </div>
              <span class="badge-neutral font-mono shrink-0">{dataset.size_formatted}</span>
            </li>
          {:else}
            <li class="card-body text-sm text-surface-500">No matching datasets.</li>
          {/each}
        </ul>
      {/if}
    </section>

    <section class="card self-start" aria-label="Hugging Face datasets">
      <div class="card-header"><h2 class="font-semibold">Hugging Face</h2></div>
      <div class="card-body space-y-4">
        <form class="flex gap-2" onsubmit={search}>
          <label for="dataset-query" class="sr-only">Search datasets</label>
          <input id="dataset-query" class="input" type="search" placeholder="Search datasets…" bind:value={query} />
          <button type="submit" class="btn-primary shrink-0" disabled={datasetsStore.searching}>
            {datasetsStore.searching ? 'Searching…' : 'Search'}
          </button>
          {#if datasetsStore.searchQuery}
            <button type="button" class="btn-secondary shrink-0" onclick={() => { query = ''; datasetsStore.clearSearch(); }}>Clear</button>
          {/if}
        </form>
        {#if datasetsStore.error}<p role="alert" class="text-sm text-rose-700 dark:text-rose-400">{datasetsStore.error}</p>{/if}
        <p class="section-title">{showTrending ? 'Trending' : `Results for “${datasetsStore.searchQuery}”`}</p>
        {#if shown.length === 0 && !datasetsStore.searching}
          <p class="text-sm text-surface-500">{showTrending ? 'Nothing to show; check the internet connection.' : 'Nothing found.'}</p>
        {/if}
        <ul class="space-y-2">
          {#each shown as result (result.id)}
            <li class="flex items-center justify-between gap-2 rounded-lg border border-[var(--paper-border)] bg-[var(--paper-card-muted)]/50 p-3">
              <div class="min-w-0">
                <p class="truncate text-sm font-medium">{result.id}</p>
                <p class="text-xs text-surface-500 font-mono">{result.downloads_formatted} downloads · {result.likes} likes</p>
                {#if result.description}<p class="mt-1 line-clamp-2 text-xs text-surface-500">{result.description}</p>{/if}
              </div>
              {#if cachedNames.has(result.id)}
                <span class="badge-success shrink-0">Downloaded</span>
              {:else}
                <button type="button" class="btn-secondary btn-sm shrink-0" onclick={() => download(result.id)}>Download</button>
              {/if}
            </li>
          {/each}
        </ul>
      </div>
    </section>
  </div>

  <!-- Document-to-Dataset Recipe Builder -->
  <section class="card" aria-label="Build Dataset from Documents">
    <div class="card-header flex items-center justify-between gap-3">
      <div>
        <h2 class="font-semibold">Build Dataset from Documents</h2>
        <p class="text-xs text-surface-500 mt-0.5">
          Convert PDF, Markdown, TXT, HTML, DOCX, CSV, or JSON files into a training JSONL dataset.
        </p>
      </div>
      <button type="button" class="btn-secondary btn-sm" onclick={addDocumentFile}>Add Document</button>
    </div>
    <form class="card-body space-y-4" onsubmit={buildRecipe}>
      {#if docPaths.length === 0}
        <p class="text-sm text-surface-500">No documents added yet. Click &ldquo;Add Document&rdquo; to select local files.</p>
      {:else}
        <ul class="space-y-1.5">
          {#each docPaths as docPath}
            <li class="flex items-center justify-between gap-2 rounded-lg border border-[var(--paper-border)] bg-[var(--paper-card-muted)]/60 px-3 py-1.5 text-xs font-mono">
              <span class="truncate">{docPath}</span>
              <button type="button" class="btn-ghost btn-sm text-rose-600 shrink-0" onclick={() => removeDocumentFile(docPath)}>Remove</button>
            </li>
          {/each}
        </ul>
      {/if}

      <div class="grid grid-cols-1 md:grid-cols-4 gap-3">
        <div>
          <label class="label" for="doc-recipe-mode">Recipe Format</label>
          <select id="doc-recipe-mode" class="input text-sm" bind:value={recipeMode}>
            <option value="section_qa">Chat Q&amp;A (messages)</option>
            <option value="pretrain_text">Continued Pretrain (text)</option>
            <option value="prompt_completion">Prompt / Completion</option>
          </select>
        </div>
        <div>
          <label class="label" for="doc-chunk-chars">Chunk Size (chars)</label>
          <input id="doc-chunk-chars" type="number" class="input text-sm font-mono" min="256" max="16384" step="128" bind:value={chunkChars} />
        </div>
        <div>
          <label class="label" for="doc-topic-hint">Topic Hint (optional)</label>
          <input id="doc-topic-hint" type="text" class="input text-sm" placeholder="e.g. Metal kernels" bind:value={topicHint} />
        </div>
        <div>
          <label class="label" for="doc-output">Output JSONL</label>
          <input id="doc-output" type="text" class="input text-sm font-mono" placeholder="custom-docs.jsonl" bind:value={recipeOutput} />
        </div>
      </div>

      {#if recipeError}
        <p role="alert" class="text-sm text-rose-700 dark:text-rose-400">{recipeError}</p>
      {/if}

      <div class="flex flex-wrap items-center gap-3">
        <button type="submit" class="btn-primary btn-sm" disabled={docPaths.length === 0 || buildingRecipe}>
          {buildingRecipe ? 'Building JSONL…' : 'Build JSONL'}
        </button>
        {#if recipeReport}
          <span class="text-xs text-surface-500 font-mono">
            Wrote {recipeReport.rows_written} rows (~{recipeReport.approx_tokens} tok) from {recipeReport.files_processed} file(s)
          </span>
          <a href={`/run/train?dataset=${encodeURIComponent(recipeReport.output_path)}`} class="btn-secondary btn-sm ml-auto">
            Train on this dataset →
          </a>
        {/if}
      </div>
    </form>
  </section>

  <DatasetWorkbench />
</div>
