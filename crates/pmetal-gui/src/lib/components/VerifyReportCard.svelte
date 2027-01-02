<script lang="ts">
  import { formatBytes } from '#lib/utils.js';

  interface Props {
    report: Record<string, unknown>;
  }

  let { report }: Props = $props();

  const errors = $derived([
    ...(Array.isArray(report.problems) ? report.problems.map(String) : []),
    ...(Array.isArray(report.errors) ? report.errors.map(String) : []),
  ]);

  const statusOk = $derived.by(() => {
    if (typeof report.complete === 'boolean') return report.complete;
    if (Array.isArray(report.problems) && report.problems.length > 0) return false;
    if (typeof report.ok === 'boolean') return report.ok;
    if (typeof report.valid === 'boolean') return report.valid;
    if (typeof report.status === 'string') return ['ok', 'pass', 'valid', 'verified'].includes(report.status.toLowerCase());
    if (Array.isArray(report.errors)) return report.errors.length === 0;
    return true;
  });

  const warnings = $derived(
    Array.isArray(report.warnings) ? report.warnings.map(String) : [],
  );

  const metrics = $derived.by(() => {
    const entries: Array<{ label: string; value: string }> = [];
    for (const [k, v] of Object.entries(report)) {
      if (['complete', 'ok', 'valid', 'status', 'problems', 'errors', 'warnings', 'shards', 'files', 'missing_keys', 'unexpected_keys'].includes(k)) {
        continue;
      }
      if (v === null || v === undefined || typeof v === 'object') continue;
      entries.push({
        label: k === 'weight_bytes' ? 'weight size' : k.replace(/_/g, ' '),
        value:
          k === 'weight_bytes' && typeof v === 'number'
            ? formatBytes(v)
            : typeof v === 'number'
              ? v.toLocaleString()
              : String(v),
      });
    }
    return entries;
  });

  const shards = $derived(
    Array.isArray(report.shards)
      ? report.shards.map((s) => (typeof s === 'string' ? s : JSON.stringify(s)))
      : Array.isArray(report.files)
        ? report.files.map((s) => (typeof s === 'string' ? s : JSON.stringify(s)))
        : [],
  );
</script>

<div class="rounded-xl border {statusOk ? 'border-emerald-300 dark:border-emerald-800 bg-emerald-50/40 dark:bg-emerald-950/20' : 'border-rose-300 dark:border-rose-800 bg-rose-50/40 dark:bg-rose-950/20'} p-3.5 space-y-3 text-xs">
  <div class="flex items-center justify-between gap-2">
    <span class="font-semibold text-[var(--ink-primary)]">Checkpoint verification</span>
    <span class={statusOk ? 'badge-success' : 'badge-danger'}>
      {statusOk ? 'Verified' : 'Issues found'}
    </span>
  </div>

  {#if metrics.length > 0}
    <dl class="grid grid-cols-2 gap-2">
      {#each metrics as m (m.label)}
        <div class="rounded-lg border border-[var(--paper-border)] bg-[var(--paper-card)] px-2.5 py-1.5">
          <dt class="text-[10.5px] uppercase tracking-wide text-surface-500">{m.label}</dt>
          <dd class="font-mono font-medium mt-0.5 break-all">{m.value}</dd>
        </div>
      {/each}
    </dl>
  {/if}

  {#if errors.length > 0}
    <div class="space-y-1">
      <p class="font-semibold text-rose-800 dark:text-rose-300">Errors ({errors.length})</p>
      <ul class="list-disc ml-4 space-y-0.5 text-rose-700 dark:text-rose-300">
        {#each errors as err}
          <li class="break-words">{err}</li>
        {/each}
      </ul>
    </div>
  {/if}

  {#if warnings.length > 0}
    <div class="space-y-1">
      <p class="font-semibold text-amber-800 dark:text-amber-300">Warnings ({warnings.length})</p>
      <ul class="list-disc ml-4 space-y-0.5 text-amber-700 dark:text-amber-300">
        {#each warnings as warn}
          <li class="break-words">{warn}</li>
        {/each}
      </ul>
    </div>
  {/if}

  {#if shards.length > 0}
    <details class="rounded-lg border border-[var(--paper-border)] bg-[var(--paper-card)] px-2.5 py-1.5">
      <summary class="cursor-pointer font-medium">Weight shards ({shards.length})</summary>
      <ul class="mt-1.5 max-h-32 overflow-y-auto space-y-0.5 font-mono text-[10.5px] text-surface-500">
        {#each shards as shard}
          <li class="truncate">{shard}</li>
        {/each}
      </ul>
    </details>
  {/if}
</div>
