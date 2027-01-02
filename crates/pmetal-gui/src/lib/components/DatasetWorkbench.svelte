<script lang="ts">
  import { errorMessage, pickFile, runDatasetTool, type DatasetToolRequest } from '#lib/api.js';
  import { toastStore } from '#lib/toast.svelte.js';

  const ACTIONS: readonly { id: DatasetToolRequest['action']; label: string }[] = [
    { id: 'preview', label: 'Preview' },
    { id: 'formats', label: 'Formats' },
    { id: 'sample', label: 'Sample' },
    { id: 'template', label: 'Template' },
    { id: 'analyze', label: 'Analyze' },
    { id: 'validate', label: 'Validate' },
    { id: 'convert', label: 'Convert' },
    { id: 'filter', label: 'Filter' },
    { id: 'split', label: 'Split' },
  ];

  let toolAction = $state<DatasetToolRequest['action']>('preview');
  let toolPath = $state('');
  let toolOutput = $state('');
  let toolModel = $state('');
  let toolLimit = $state(10);
  let toolCount = $state(25);
  let toolTemplate = $state('');
  let toolSystem = $state('');
  let toolAddGenPrompt = $state(false);
  let toolMaskPrompt = $state(false);
  let toolColumns = $state('');
  let toolPattern = $state('');
  let toolMinTokens = $state<number | null>(null);
  let toolMaxTokens = $state<number | null>(null);
  let toolInvert = $state(false);
  let toolCompleteOnly = $state(false);
  let toolDedup = $state(false);
  let toolValRatio = $state(0.1);
  let toolTestRatio = $state<number | null>(null);
  let toolStratify = $state('');
  let toolBusy = $state(false);
  let toolError = $state<string | null>(null);
  let toolOutputText = $state<string | null>(null);

  const needsPath = $derived(toolAction !== 'formats');
  const needsOutput = $derived(
    toolAction === 'convert' ||
      toolAction === 'filter' ||
      toolAction === 'split' ||
      toolAction === 'sample' ||
      toolAction === 'template',
  );

  const parsedRows = $derived.by(() => {
    const raw = toolOutputText?.trim();
    if (!raw) return null;
    try {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed) && parsed.length > 0 && typeof parsed[0] === 'object' && parsed[0] !== null) {
        return parsed as Array<Record<string, unknown>>;
      }
      if (parsed && typeof parsed === 'object' && Array.isArray((parsed as { rows?: unknown }).rows)) {
        const rows = (parsed as { rows: unknown[] }).rows;
        if (rows.length > 0 && typeof rows[0] === 'object' && rows[0] !== null) {
          return rows as Array<Record<string, unknown>>;
        }
      }
    } catch {
      const lines = raw.split('\n').map((l) => l.trim()).filter(Boolean);
      const objs: Array<Record<string, unknown>> = [];
      for (const line of lines.slice(0, 50)) {
        try {
          const item = JSON.parse(line);
          if (item && typeof item === 'object' && !Array.isArray(item)) objs.push(item as Record<string, unknown>);
          else return null;
        } catch {
          return null;
        }
      }
      if (objs.length > 0) return objs;
    }
    return null;
  });

  const tableColumns = $derived.by(() => {
    if (!parsedRows?.length) return [] as string[];
    const keys = new Set<string>();
    for (const row of parsedRows.slice(0, 20)) {
      for (const k of Object.keys(row)) keys.add(k);
    }
    return [...keys].slice(0, 6);
  });

  function formatCell(val: unknown): string {
    if (val === null || val === undefined) return '—';
    if (typeof val === 'string') return val.length > 140 ? `${val.slice(0, 140)}…` : val;
    const str = JSON.stringify(val);
    return str.length > 140 ? `${str.slice(0, 140)}…` : str;
  }

  async function pickToolFile() {
    toolError = null;
    try {
      const picked = await pickFile('Select JSONL / Parquet dataset file');
      if (picked) toolPath = picked;
    } catch (e) {
      toolError = errorMessage(e);
    }
  }

  async function execute(e: Event) {
    e.preventDefault();
    if (toolBusy || (needsPath && !toolPath.trim())) return;
    toolBusy = true;
    toolError = null;
    toolOutputText = null;
    try {
      const req: DatasetToolRequest = {
        action: toolAction,
        path: needsPath ? toolPath.trim() : null,
        output: needsOutput && toolOutput.trim() ? toolOutput.trim() : null,
        model: toolModel.trim() || null,
        limit: toolAction === 'preview' ? toolLimit : null,
        count: toolAction === 'sample' ? toolCount : null,
        template: toolAction === 'template' && toolTemplate.trim() ? toolTemplate.trim() : null,
        system: toolAction === 'template' && toolSystem.trim() ? toolSystem.trim() : null,
        add_generation_prompt: toolAction === 'template' ? toolAddGenPrompt : null,
        mask_prompt: toolAction === 'template' ? toolMaskPrompt : null,
        columns: toolAction === 'convert' && toolColumns.trim() ? toolColumns.trim() : null,
        pattern: toolAction === 'filter' && toolPattern.trim() ? toolPattern.trim() : null,
        min_tokens: toolAction === 'filter' ? toolMinTokens : null,
        max_tokens: toolAction === 'filter' ? toolMaxTokens : null,
        invert: toolAction === 'filter' ? toolInvert : null,
        complete_only: toolAction === 'filter' ? toolCompleteOnly : null,
        dedup: toolAction === 'filter' ? toolDedup : null,
        val_ratio: toolAction === 'split' ? toolValRatio : null,
        test_ratio: toolAction === 'split' ? toolTestRatio : null,
        stratify: toolAction === 'split' && toolStratify.trim() ? toolStratify.trim() : null,
      };
      toolOutputText = await runDatasetTool(req);
    } catch (err) {
      toolError = errorMessage(err);
    } finally {
      toolBusy = false;
    }
  }

  async function copyRow(row: Record<string, unknown>) {
    await navigator.clipboard.writeText(JSON.stringify(row, null, 2));
    toastStore.success('Copied row JSON');
  }
</script>

<section class="card" aria-label="Dataset CLI Workbench">
  <div class="card-header flex flex-wrap items-center justify-between gap-3">
    <div>
      <h2 class="font-semibold">Dataset Workbench</h2>
      <p class="text-xs text-surface-500 mt-0.5">
        Preview rows, inspect formats, apply templates, filter tokens/regex, sample, validate, convert, or stratify splits.
      </p>
    </div>
    <div class="flex flex-wrap gap-1" role="tablist" aria-label="Dataset actions">
      {#each ACTIONS as act (act.id)}
        <button
          type="button"
          role="tab"
          aria-selected={toolAction === act.id}
          class={toolAction === act.id ? 'btn-primary btn-sm' : 'btn-secondary btn-sm'}
          onclick={() => {
            toolAction = act.id;
            toolOutputText = null;
            toolError = null;
          }}
        >
          {act.label}
        </button>
      {/each}
    </div>
  </div>

  <form class="card-body space-y-4" onsubmit={execute}>
    {#if needsPath || needsOutput || toolAction === 'analyze' || toolAction === 'validate' || toolAction === 'template'}
      <div class="grid grid-cols-1 md:grid-cols-2 gap-3">
        {#if needsPath}
          <div>
            <label class="label" for="ds-tool-path">Dataset File Path</label>
            <div class="flex gap-2">
              <input id="ds-tool-path" type="text" class="input text-sm font-mono" placeholder="/path/to/train.jsonl" bind:value={toolPath} />
              <button type="button" class="btn-secondary btn-sm shrink-0" onclick={pickToolFile}>File</button>
            </div>
          </div>
        {/if}
        {#if toolAction === 'analyze' || toolAction === 'validate' || toolAction === 'template'}
          <div>
            <label class="label" for="ds-tool-model">Tokenizer / Model (optional)</label>
            <input id="ds-tool-model" type="text" class="input text-sm font-mono" placeholder="Qwen/Qwen3-0.6B" bind:value={toolModel} />
          </div>
        {/if}
        {#if needsOutput}
          <div>
            <label class="label" for="ds-tool-out">Output Path / Directory</label>
            <input id="ds-tool-out" type="text" class="input text-sm font-mono" placeholder="/path/to/output.jsonl" bind:value={toolOutput} />
          </div>
        {/if}
      </div>
    {/if}

    {#if toolAction === 'preview'}
      <div class="w-40">
        <label class="label" for="ds-tool-limit">Preview Rows</label>
        <input id="ds-tool-limit" type="number" min="1" max="100" class="input text-sm font-mono" bind:value={toolLimit} />
      </div>
    {:else if toolAction === 'sample'}
      <div class="w-40">
        <label class="label" for="ds-tool-count">Sample Count</label>
        <input id="ds-tool-count" type="number" min="1" max="100000" class="input text-sm font-mono" bind:value={toolCount} />
      </div>
    {:else if toolAction === 'template'}
      <div class="grid grid-cols-1 md:grid-cols-2 gap-3">
        <div>
          <label class="label" for="ds-tool-template">Template</label>
          <select id="ds-tool-template" class="input text-sm font-mono" bind:value={toolTemplate}>
            <option value="">Model default</option>
            <option value="auto">auto</option>
            <option value="chatml">chatml</option>
            <option value="llama3">llama3</option>
            <option value="llama2">llama2</option>
            <option value="mistral">mistral</option>
            <option value="qwen">qwen</option>
            <option value="phi">phi</option>
            <option value="gemma">gemma</option>
            <option value="raw">raw</option>
          </select>
        </div>
        <div>
          <label class="label" for="ds-tool-system">System Prompt (optional)</label>
          <input id="ds-tool-system" type="text" class="input text-sm" placeholder="Used when rows lack a system turn" bind:value={toolSystem} />
        </div>
      </div>
      <div class="flex flex-wrap items-center gap-5 text-sm">
        <label class="flex items-center gap-2 cursor-pointer">
          <input type="checkbox" class="rounded" bind:checked={toolAddGenPrompt} />
          <span>Add generation prompt</span>
        </label>
        <label class="flex items-center gap-2 cursor-pointer">
          <input type="checkbox" class="rounded" bind:checked={toolMaskPrompt} />
          <span>Mask prompt tokens</span>
        </label>
      </div>
    {:else if toolAction === 'convert'}
      <div>
        <label class="label" for="ds-tool-cols">Column Mapping (optional)</label>
        <input id="ds-tool-cols" type="text" class="input text-sm font-mono" placeholder="prompt=instruction,response=output" bind:value={toolColumns} />
      </div>
    {:else if toolAction === 'filter'}
      <div class="grid grid-cols-1 md:grid-cols-3 gap-3">
        <div>
          <label class="label" for="ds-tool-pattern">Regex Filter Pattern</label>
          <input id="ds-tool-pattern" type="text" class="input text-sm font-mono" placeholder="Keep rows matching regex" bind:value={toolPattern} />
        </div>
        <div>
          <label class="label" for="ds-tool-min-tok">Min Tokens</label>
          <input id="ds-tool-min-tok" type="number" min="0" class="input text-sm font-mono" placeholder="Any" bind:value={toolMinTokens} />
        </div>
        <div>
          <label class="label" for="ds-tool-max-tok">Max Tokens</label>
          <input id="ds-tool-max-tok" type="number" min="1" class="input text-sm font-mono" placeholder="Any" bind:value={toolMaxTokens} />
        </div>
      </div>
      <div class="flex flex-wrap items-center gap-5 text-sm">
        <label class="flex items-center gap-2 cursor-pointer">
          <input type="checkbox" class="rounded" bind:checked={toolDedup} />
          <span>Deduplicate exact rows</span>
        </label>
        <label class="flex items-center gap-2 cursor-pointer">
          <input type="checkbox" class="rounded" bind:checked={toolInvert} />
          <span>Invert match</span>
        </label>
        <label class="flex items-center gap-2 cursor-pointer">
          <input type="checkbox" class="rounded" bind:checked={toolCompleteOnly} />
          <span>Complete turns only</span>
        </label>
      </div>
    {:else if toolAction === 'split'}
      <div class="grid grid-cols-1 md:grid-cols-3 gap-3 items-end">
        <div>
          <label class="label" for="ds-tool-ratio">Validation Ratio</label>
          <input id="ds-tool-ratio" type="number" step="0.01" min="0.01" max="0.9" class="input text-sm font-mono" bind:value={toolValRatio} />
        </div>
        <div>
          <label class="label" for="ds-tool-test-ratio">Test Ratio (optional)</label>
          <input id="ds-tool-test-ratio" type="number" step="0.01" min="0.0" max="0.8" class="input text-sm font-mono" placeholder="None" bind:value={toolTestRatio} />
        </div>
        <div>
          <label class="label" for="ds-tool-stratify">Stratify Column (optional)</label>
          <input id="ds-tool-stratify" type="text" class="input text-sm font-mono" placeholder="e.g. category" bind:value={toolStratify} />
        </div>
      </div>
    {/if}

    {#if toolError}
      <p role="alert" class="text-sm text-rose-700 dark:text-rose-400">{toolError}</p>
    {/if}

    <button type="submit" class="btn-primary btn-sm" disabled={(needsPath && !toolPath.trim()) || toolBusy}>
      {toolBusy ? `Running ${toolAction}…` : `Run ${toolAction}`}
    </button>

    {#if parsedRows && tableColumns.length > 0}
      <div class="rounded-xl border border-[var(--paper-border)] overflow-hidden">
        <div class="overflow-x-auto max-h-96">
          <table class="w-full text-xs">
            <thead class="text-left bg-[var(--paper-card-muted)] border-b border-[var(--paper-border)] sticky top-0">
              <tr>
                <th class="px-3 py-2 font-mono text-surface-500">#</th>
                {#each tableColumns as col (col)}
                  <th class="px-3 py-2 font-semibold">{col}</th>
                {/each}
                <th class="px-3 py-2 text-right font-semibold">Action</th>
              </tr>
            </thead>
            <tbody class="divide-y divide-[var(--paper-border)]">
              {#each parsedRows as row, i (i)}
                <tr class="hover:bg-[var(--paper-card-muted)]/40 align-top">
                  <td class="px-3 py-2 font-mono text-surface-500">{i + 1}</td>
                  {#each tableColumns as col (col)}
                    <td class="px-3 py-2 max-w-[260px] break-words font-mono text-[11px]">{formatCell(row[col])}</td>
                  {/each}
                  <td class="px-3 py-2 text-right whitespace-nowrap">
                    <button type="button" class="btn-ghost btn-sm" onclick={() => void copyRow(row)}>Copy</button>
                  </td>
                </tr>
              {/each}
            </tbody>
          </table>
        </div>
      </div>
    {:else if toolOutputText}
      <pre class="max-h-72 overflow-auto rounded-lg bg-[#141919] p-3 font-mono text-xs text-[#e8e6e0] whitespace-pre-wrap">{toolOutputText}</pre>
    {/if}
  </form>
</section>
