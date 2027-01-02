<script lang="ts">
  import { errorMessage, runDoctor, type DoctorReport } from '#lib/api.js';

  interface Props {
    autoRun?: boolean;
  }

  let { autoRun = false }: Props = $props();

  let running = $state(false);
  let error = $state<string | null>(null);
  let report = $state<DoctorReport | null>(null);

  async function execute() {
    if (running) return;
    running = true;
    error = null;
    try {
      report = await runDoctor();
    } catch (e) {
      error = errorMessage(e);
    } finally {
      running = false;
    }
  }

  $effect(() => {
    if (autoRun && !report && !running && !error) {
      void execute();
    }
  });

  const parsedChecks = $derived.by(() => {
    const raw = report?.checks;
    if (!raw) return [] as Array<{ name: string; status: string; detail: string; fix: string }>;
    if (Array.isArray(raw)) {
      return raw.map((item, i) => {
        const obj = (item && typeof item === 'object' ? item : {}) as Record<string, unknown>;
        return {
          name: String(obj.name ?? obj.check ?? obj.id ?? `Check ${i + 1}`),
          status: String(obj.status ?? (obj.ok === false ? 'fail' : obj.ok === true ? 'ok' : 'info')),
          detail: String(obj.message ?? obj.detail ?? obj.value ?? ''),
          fix: typeof obj.fix === 'string' ? obj.fix : '',
        };
      });
    }
    if (typeof raw === 'object') {
      return Object.entries(raw as Record<string, unknown>).map(([k, v]) => {
        if (v && typeof v === 'object') {
          const o = v as Record<string, unknown>;
          return {
            name: k.replace(/_/g, ' '),
            status: String(o.status ?? (o.ok === false ? 'fail' : o.ok === true ? 'ok' : 'info')),
            detail: String(o.message ?? o.detail ?? o.value ?? ''),
            fix: typeof o.fix === 'string' ? o.fix : '',
          };
        }
        return { name: k.replace(/_/g, ' '), status: v === false ? 'fail' : 'ok', detail: String(v), fix: '' };
      });
    }
    return [];
  });

  function badgeFor(status: string): string {
    const l = status.toLowerCase();
    if (['ok', 'pass', 'passed', 'ready', 'true'].includes(l)) return 'badge-success';
    if (['warn', 'warning', 'skipped'].includes(l)) return 'badge-warning';
    if (['fail', 'failed', 'error', 'missing', 'false'].includes(l)) return 'badge-danger';
    return 'badge-neutral';
  }
</script>

<section id="doctor" class="card" aria-label="Environment diagnostics">
  <div class="card-header flex flex-wrap items-center justify-between gap-2">
    <div class="flex items-center gap-2">
      <h2 class="font-semibold">Diagnostics (Doctor)</h2>
      {#if report}
        <span class={report.ok ? 'badge-success' : 'badge-warning'}>
          {report.ok ? 'Healthy' : 'Attention'}
        </span>
      {/if}
    </div>
    <button type="button" class="btn-secondary btn-sm" disabled={running} onclick={execute}>
      {running ? 'Running checks…' : report ? 'Re-run doctor' : 'Run doctor'}
    </button>
  </div>
  <div class="card-body space-y-3">
    {#if error}
      <p role="alert" class="text-sm text-rose-700 dark:text-rose-400">{error}</p>
    {:else if !report && !running}
      <p class="text-sm text-surface-500">
        Verify Metal runtime, CLI binary, model cache, RDMA readiness, and toolchain health.
      </p>
    {:else if parsedChecks.length > 0}
      <div class="grid grid-cols-1 md:grid-cols-2 gap-2.5">
        {#each parsedChecks as check (check.name)}
          <div class="rounded-lg border border-[var(--paper-border)] bg-[var(--paper-card-muted)]/60 px-3 py-2.5 flex items-start justify-between gap-3">
            <div class="min-w-0">
              <p class="text-xs font-semibold capitalize text-[var(--ink-primary)]">{check.name}</p>
              {#if check.detail}
                <p class="text-[11.5px] text-surface-500 mt-0.5 break-words">{check.detail}</p>
              {/if}
              {#if check.fix}
                <p class="text-[11px] font-mono text-[var(--teal-soft-ink)] mt-1 break-words">Fix: {check.fix}</p>
              {/if}
            </div>
            <span class="{badgeFor(check.status)} uppercase text-[10px] shrink-0">{check.status}</span>
          </div>
        {/each}
      </div>
    {:else if report?.output}
      <pre class="max-h-64 overflow-auto rounded-lg bg-[#141919] p-3 font-mono text-xs text-[#e8e6e0] whitespace-pre-wrap">{report.output}</pre>
    {/if}
  </div>
</section>
