<script lang="ts">
  import { onMount } from 'svelte';
  import { datasetsStore, downloadsStore } from '#lib/stores.svelte.js';
  import {
    buildDatasetFromDocuments,
    errorMessage,
    pickFile,
    runDatasetTool,
  } from '#lib/api.js';
  import type { DatasetRecipeMode, DatasetToolRequest, DocIngestReport } from '#lib/api.js';
  import { formatBytes, formatEta, getStatusBadgeClass } from '#lib/utils.js';

  let localQuery = $state('');
  const localDatasets = $derived(datasetsStore.cached.filter(d =>
    [d.name, d.path].some(v => v.toLowerCase().includes(localQuery.trim().toLowerCase()))
  ));
  let query = $state('');
  let downloadError = $state<string | null>(null);

  // Document-to-dataset recipe builder state
  let docPaths = $state<string[]>([]);
  let recipeMode = $state<DatasetRecipeMode>('section_qa');
  let chunkChars = $state(1800);
  let topicHint = $state('');
  let recipeOutput = $state('custom-docs.jsonl');
  let buildingRecipe = $state(false);
  let recipeError = $state<string | null>(null);
  let recipeReport = $state<DocIngestReport | null>(null);

  // CLI Dataset Workbench state (`pmetal dataset ...`)
  let toolAction = $state<DatasetToolRequest['action']>('analyze');
  let toolPath = $state('');
  let toolOutput = $state('');
  let toolModel = $state('');
  let toolValRatio = $state(0.1);
  let toolPattern = $state('');
  let toolDedup = $state(false);
  let toolShuffle = $state(false);
  let toolBusy = $state(false);
  let toolError = $state<string | null>(null);
  let toolOutputText = $state<string | null>(null);

  async function pickToolFile() {
    toolError = null;
    try {
      const picked = await pickFile('Select JSONL / Parquet dataset file');
      if (picked) toolPath = picked;
    } catch (e) {
      toolError = errorMessage(e);
    }
  }

  async function executeDatasetTool(e: Event) {
    e.preventDefault();
    if (!toolPath.trim() || toolBusy) return;
    toolBusy = true;
    toolError = null;
    toolOutputText = null;
    try {
      toolOutputText = await runDatasetTool({
        action: toolAction,
        path: toolPath.trim(),
        output: toolOutput.trim() || null,
        model: toolModel.trim() || null,
        val_ratio: toolAction === 'split' ? toolValRatio : null,
        pattern: toolAction === 'filter' && toolPattern.trim() ? toolPattern.trim() : null,
        dedup: toolAction === 'filter' ? toolDedup : null,
        shuffle: toolAction === 'split' ? toolShuffle : null,
      });
    } catch (err) {
      toolError = errorMessage(err);
    } finally {
      toolBusy = false;
    }
  }

  async function addDocumentFile() {
    recipeError = null;
    try {
      const picked = await pickFile('Select PDF, Markdown, TXT, HTML, DOCX, CSV, or JSON file');
      if (picked && !docPaths.includes(picked)) {
        docPaths = [...docPaths, picked];
      }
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
    <h1 class="text-2xl font-bold text-surface-900 dark:text-surface-100">Datasets</h1>
    <p class="text-surface-500 dark:text-surface-400 mt-1">
      Datasets in the Hugging Face cache, and the Hub. To train on a file of your own, give its path in the training form.
    </p>
  </div>

  {#if downloadError}<p role="alert" class="text-sm text-red-600 dark:text-red-400">{downloadError}</p>{/if}

  {#if datasetDownloads.length > 0}
    <section class="card" aria-label="Downloads">
      <ul class="divide-y divide-surface-200 dark:divide-surface-700">
        {#each datasetDownloads as d (d.id)}
          <li class="px-6 py-3">
            <div class="flex items-center justify-between gap-3">
              <span class="truncate text-sm font-medium">{d.model_id}</span>
              <span class="flex items-center gap-2">
                <span class={getStatusBadgeClass(d.state)}>{d.state}</span>
                {#if d.state === 'queued' || d.state === 'downloading'}
                  <button class="btn-ghost btn-sm" onclick={() => downloadsStore.cancel(d.id)}>Cancel</button>
                {/if}
              </span>
            </div>
            {#if d.state === 'downloading' && d.total_bytes > 0}
              <div class="progress-bar mt-2" role="progressbar" aria-label={`Downloading ${d.model_id}`} aria-valuemin="0" aria-valuemax="100" aria-valuenow={Math.round((d.bytes_done / d.total_bytes) * 100)}>
                <div class="progress-bar-fill" style={`width: ${(d.bytes_done / d.total_bytes) * 100}%`}></div>
              </div>
              <p class="mt-1 text-xs text-surface-500">{formatBytes(d.bytes_done)} of {formatBytes(d.total_bytes)}{#if d.eta_seconds} · {formatEta(d.eta_seconds)} left{/if}</p>
            {:else if d.state === 'failed'}
              <p role="alert" class="mt-1 text-xs text-red-600 dark:text-red-400">{d.error}</p>
            {/if}
          </li>
        {/each}
      </ul>
    </section>
  {/if}

  <div class="grid grid-cols-1 gap-6 lg:grid-cols-2">
    <section class="card self-start" aria-label="Datasets on this Mac">
      <div class="card-header flex items-center justify-between gap-2">
        <h2 class="font-semibold">On this Mac</h2>
        <button class="btn-secondary btn-sm" onclick={() => datasetsStore.refreshCached()} disabled={datasetsStore.loading}>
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
          <div class="w-4 h-4 border-2 border-accent-500 border-t-transparent rounded-full animate-spin"></div>
          <span>Scanning cached datasets…</span>
        </div>
      {:else if datasetsStore.cached.length === 0}
        <p class="p-6 text-sm text-surface-500">{datasetsStore.error && !datasetsStore.loaded ? 'Local scan failed. Try Rescan.' : 'Download a dataset from Hugging Face to see it here.'}</p>
      {:else}
        <ul class="divide-y divide-surface-200 dark:divide-surface-700">
          {#each localDatasets as dataset (dataset.path)}
            <li class="px-6 py-3">
              <p class="text-sm font-medium break-all">{dataset.name}</p>
              <p class="text-xs text-surface-500">{dataset.size_formatted}</p>
              <p class="break-all font-mono text-xs text-surface-400">{dataset.path}</p>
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
          <button class="btn-primary shrink-0" disabled={datasetsStore.searching}>{datasetsStore.searching ? 'Searching…' : 'Search'}</button>
          {#if datasetsStore.searchQuery}
            <button type="button" class="btn-secondary shrink-0" onclick={() => { query = ''; datasetsStore.clearSearch(); }}>Clear</button>
          {/if}
        </form>
        {#if datasetsStore.error}<p role="alert" class="text-sm text-red-600 dark:text-red-400">{datasetsStore.error}</p>{/if}
        <p class="section-title">{showTrending ? 'Trending' : `Results for “${datasetsStore.searchQuery}”`}</p>
        {#if shown.length === 0 && !datasetsStore.searching}
          <p class="text-sm text-surface-500">{showTrending ? 'Nothing to show; check the internet connection.' : 'Nothing found.'}</p>
        {/if}
        <ul class="space-y-2">
          {#each shown as result (result.id)}
            <li class="flex items-center justify-between gap-2 rounded-lg bg-surface-50 p-3 dark:bg-surface-700/40">
              <div class="min-w-0">
                <p class="truncate text-sm font-medium">{result.id}</p>
                <p class="text-xs text-surface-500">{result.downloads_formatted} downloads · {result.likes} likes</p>
                {#if result.description}<p class="mt-1 line-clamp-2 text-xs text-surface-500">{result.description}</p>{/if}
              </div>
              {#if cachedNames.has(result.id)}
                <span class="badge-success shrink-0">Downloaded</span>
              {:else}
                <button class="btn-secondary btn-sm shrink-0" onclick={() => download(result.id)}>Download</button>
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
          Convert PDF, Markdown, TXT, HTML, DOCX, CSV, or JSON files directly into a training JSONL dataset.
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
            <li class="flex items-center justify-between gap-2 rounded bg-surface-50 dark:bg-surface-700/40 px-3 py-1.5 text-xs font-mono">
              <span class="truncate">{docPath}</span>
              <button type="button" class="btn-ghost btn-sm text-red-500 shrink-0" onclick={() => removeDocumentFile(docPath)}>Remove</button>
            </li>
          {/each}
        </ul>
      {/if}

      <div class="grid grid-cols-1 md:grid-cols-4 gap-3">
        <div>
          <label class="label text-xs" for="doc-recipe-mode">Recipe Format</label>
          <select id="doc-recipe-mode" class="input text-sm" bind:value={recipeMode}>
            <option value="section_qa">Chat Q&amp;A (messages)</option>
            <option value="pretrain_text">Continued Pretrain (text)</option>
            <option value="prompt_completion">Prompt / Completion</option>
          </select>
        </div>
        <div>
          <label class="label text-xs" for="doc-chunk-chars">Chunk Size (chars)</label>
          <input id="doc-chunk-chars" type="number" class="input text-sm" min="256" max="16384" step="128" bind:value={chunkChars} />
        </div>
        <div>
          <label class="label text-xs" for="doc-topic-hint">Topic Hint (optional)</label>
          <input id="doc-topic-hint" type="text" class="input text-sm" placeholder="e.g. Metal kernels" bind:value={topicHint} />
        </div>
        <div>
          <label class="label text-xs" for="doc-output">Output JSONL (under output dir)</label>
          <input id="doc-output" type="text" class="input text-sm" placeholder="custom-docs.jsonl" bind:value={recipeOutput} />
        </div>
      </div>

      {#if recipeError}
        <p role="alert" class="text-sm text-red-600 dark:text-red-400">{recipeError}</p>
      {/if}

      <div class="flex items-center gap-3">
        <button class="btn-primary" disabled={docPaths.length === 0 || buildingRecipe}>
          {buildingRecipe ? 'Building JSONL…' : 'Build JSONL'}
        </button>
        {#if recipeReport}
          <span class="text-xs text-surface-600 dark:text-surface-400">
            Wrote {recipeReport.rows_written} rows (~{recipeReport.approx_tokens} tokens) from {recipeReport.files_processed} file(s)
          </span>
          <a
            href={`/run/train?dataset=${encodeURIComponent(recipeReport.output_path)}`}
            class="btn-secondary btn-sm ml-auto"
          >
            Train on this dataset →
          </a>
        {/if}
      </div>

      {#if recipeReport && recipeReport.sample_rows.length > 0}
        <details class="rounded-lg border border-surface-200 dark:border-surface-700 p-3 text-xs">
          <summary class="cursor-pointer font-medium text-surface-600 dark:text-surface-300">
            Preview sample rows ({recipeReport.sample_rows.length})
          </summary>
          <pre class="mt-2 max-h-60 overflow-auto font-mono text-[11px] text-surface-700 dark:text-surface-300">{JSON.stringify(recipeReport.sample_rows, null, 2)}</pre>
        </details>
      {/if}
    </form>
  </section>

  <!-- CLI Dataset Workbench -->
  <section class="card" aria-label="Dataset CLI Workbench">
    <div class="card-header flex flex-wrap items-center justify-between gap-2">
      <div>
        <h2 class="font-semibold">Dataset Workbench</h2>
        <p class="text-xs text-surface-500 mt-0.5">
          Analyze token distributions, validate schema, convert formats, filter duplicates/regex, or split train/eval shards.
        </p>
      </div>
      <div class="flex flex-wrap gap-1">
        {#each ['analyze', 'validate', 'convert', 'filter', 'split'] as act (act)}
          <button
            type="button"
            class={toolAction === act ? 'btn-primary btn-sm capitalize' : 'btn-secondary btn-sm capitalize'}
            onclick={() => {
              toolAction = act as DatasetToolRequest['action'];
              toolOutputText = null;
              toolError = null;
            }}
          >
            {act}
          </button>
        {/each}
      </div>
    </div>
    <form class="card-body space-y-4" onsubmit={executeDatasetTool}>
      <div class="grid grid-cols-1 md:grid-cols-2 gap-3">
        <div>
          <label class="label text-xs" for="ds-tool-path">Dataset File Path</label>
          <div class="flex gap-2">
            <input id="ds-tool-path" type="text" class="input text-sm" placeholder="/path/to/train.jsonl" bind:value={toolPath} />
            <button type="button" class="btn-secondary btn-sm shrink-0" onclick={pickToolFile}>File</button>
          </div>
        </div>
        {#if toolAction === 'analyze' || toolAction === 'validate'}
          <div>
            <label class="label text-xs" for="ds-tool-model">Tokenizer Model (optional)</label>
            <input id="ds-tool-model" type="text" class="input text-sm" placeholder="Qwen/Qwen3-0.6B" bind:value={toolModel} />
          </div>
        {:else}
          <div>
            <label class="label text-xs" for="ds-tool-out">Output Path / Directory</label>
            <input id="ds-tool-out" type="text" class="input text-sm" placeholder="/path/to/output.jsonl" bind:value={toolOutput} />
          </div>
        {/if}
      </div>

      {#if toolAction === 'filter'}
        <div class="flex flex-wrap items-center gap-4">
          <div class="flex-1 min-w-[200px]">
            <label class="label text-xs" for="ds-tool-pattern">Regex Filter Pattern (optional)</label>
            <input id="ds-tool-pattern" type="text" class="input text-sm" placeholder="Keep rows matching regex" bind:value={toolPattern} />
          </div>
          <label class="flex items-center gap-2 text-sm mt-4 cursor-pointer">
            <input type="checkbox" class="rounded" bind:checked={toolDedup} />
            <span>Deduplicate exact rows</span>
          </label>
        </div>
      {:else if toolAction === 'split'}
        <div class="flex flex-wrap items-center gap-4">
          <div class="w-40">
            <label class="label text-xs" for="ds-tool-ratio">Validation Ratio</label>
            <input id="ds-tool-ratio" type="number" step="0.01" min="0.01" max="0.9" class="input text-sm" bind:value={toolValRatio} />
          </div>
          <label class="flex items-center gap-2 text-sm mt-4 cursor-pointer">
            <input type="checkbox" class="rounded" bind:checked={toolShuffle} />
            <span>Shuffle before split</span>
          </label>
        </div>
      {/if}

      {#if toolError}
        <p role="alert" class="text-sm text-red-600 dark:text-red-400">{toolError}</p>
      {/if}

      <button type="submit" class="btn-primary btn-sm" disabled={!toolPath.trim() || toolBusy}>
        {toolBusy ? `Running ${toolAction}…` : `Run dataset ${toolAction}`}
      </button>

      {#if toolOutputText}
        <pre class="max-h-72 overflow-auto rounded-lg bg-surface-900 p-3 font-mono text-xs text-surface-100 whitespace-pre-wrap">{toolOutputText}</pre>
      {/if}
    </form>
  </section>
</div>
