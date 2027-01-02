<script lang="ts">
  import type { ServeMetricsResponse } from '#lib/api.js';
  import { formatBytes } from '#lib/utils.js';

  interface Props {
    data: ServeMetricsResponse | null;
    loading: boolean;
    error: string | null;
  }

  let { data, loading, error }: Props = $props();

  const m = $derived((data?.metrics ?? null) as Record<string, any> | null);

  const num = (v: unknown, fallback = 0): number =>
    typeof v === 'number' && Number.isFinite(v) ? v : fallback;
  const pct = (part: number, whole: number): number =>
    whole > 0 ? Math.min(100, Math.round((part / whole) * 100)) : 0;

  const totalRequests = $derived(num(m?.total_requests));
  const inFlight = $derived(num(m?.in_flight_requests));
  const rollingTps = $derived(num(m?.rolling_tokens_per_second));
  const ttftP50 = $derived(num(m?.ttft_p50_ms));
  const ttftP95 = $derived(num(m?.ttft_p95_ms));
  const ttftP99 = $derived(num(m?.ttft_p99_ms));
  const specDrafted = $derived(num(m?.speculative_drafted_tokens));
  const specAccepted = $derived(num(m?.speculative_accepted_tokens));
  const specReplayed = $derived(num(m?.speculative_replayed_tokens));
  const specRate = $derived(num(m?.speculative_acceptance_rate) * 100);

  const cb = $derived((m?.continuous_batching ?? null) as Record<string, unknown> | null);
  const cbSlots = $derived(num(cb?.active_slots));
  const cbMaxSlots = $derived(num(cb?.max_slots));
  const cbQueued = $derived(num(cb?.queued_requests));

  const pc = $derived((m?.prefix_cache ?? null) as Record<string, unknown> | null);
  const pcHitRate = $derived(num(pc?.hit_rate) * 100);
  const pcRamHits = $derived(num(pc?.ram_hits));
  const pcRamBytes = $derived(num(pc?.ram_bytes));
  const pcSsdHits = $derived(num(pc?.ssd_hits));
  const pcSsdBytes = $derived(num(pc?.ssd_bytes));

  const moe = $derived((m?.moe ?? null) as Record<string, unknown> | null);
  const moeHitRate = $derived(num(moe?.expert_hit_rate) * 100);
  const moeResident = $derived(num(moe?.resident_bytes));
  const moeCapacity = $derived(num(moe?.capacity_bytes));

  const mem = $derived((m?.memory ?? null) as Record<string, unknown> | null);
  const physBytes = $derived(num(mem?.phys_footprint_bytes));
  const workingSet = $derived(num(mem?.working_set_bytes));
  const memPct = $derived(pct(physBytes, workingSet));

  const recentRequests = $derived(
    Array.isArray(m?.recent_requests) ? (m.recent_requests as Array<Record<string, any>>) : [],
  );
</script>

{#if error}
  <p role="alert" class="text-sm text-rose-700 dark:text-rose-400">{error}</p>
{:else if data && !data.reachable}
  <div class="rounded-lg border border-amber-300 bg-amber-50/70 dark:border-amber-800 dark:bg-amber-950/30 p-3 text-xs text-amber-900 dark:text-amber-200">
    Port {data.port} is not responding to <code class="font-mono">/v1/metrics</code> yet.
    {#if data.error} · {data.error}{/if}
  </div>
{:else if !m}
  <p class="text-sm text-surface-500" role="status">
    {loading ? 'Fetching live /v1/metrics…' : 'Start a server or enter a port to view live telemetry.'}
  </p>
{:else}
  <div class="space-y-4">
    <!-- Top KPI Gauges -->
    <div class="grid grid-cols-2 lg:grid-cols-4 gap-3">
      <div class="rounded-xl border border-[var(--paper-border)] bg-[var(--paper-card-muted)]/60 p-3.5">
        <p class="stat-label">Requests</p>
        <p class="text-2xl font-semibold font-mono tabular-nums mt-0.5">{totalRequests.toLocaleString()}</p>
        <p class="text-[11px] text-surface-500 font-mono mt-0.5">{inFlight} in flight</p>
      </div>
      <div class="rounded-xl border border-[var(--paper-border)] bg-[var(--paper-card-muted)]/60 p-3.5">
        <p class="stat-label">Throughput</p>
        <p class="text-2xl font-semibold font-mono tabular-nums mt-0.5">{rollingTps.toFixed(1)}</p>
        <p class="text-[11px] text-surface-500 mt-0.5">rolling tok/s</p>
      </div>
      <div class="rounded-xl border border-[var(--paper-border)] bg-[var(--paper-card-muted)]/60 p-3.5">
        <p class="stat-label">TTFT p50 / p95 / p99</p>
        <p class="text-lg font-semibold font-mono tabular-nums mt-1">
          {ttftP50.toFixed(0)} <span class="opacity-50">/</span> {ttftP95.toFixed(0)} <span class="opacity-50">/</span> {ttftP99.toFixed(0)}
        </p>
        <p class="text-[11px] text-surface-500 mt-0.5">milliseconds</p>
      </div>
      <div class="rounded-xl border border-[var(--paper-border)] bg-[var(--paper-card-muted)]/60 p-3.5">
        <p class="stat-label">Memory Footprint</p>
        <p class="text-lg font-semibold font-mono tabular-nums mt-1">{formatBytes(physBytes)}</p>
        <div class="progress-bar h-1.5 mt-1.5">
          <div class="progress-bar-fill {memPct > 85 ? 'bg-rose-500' : memPct > 70 ? 'bg-amber-500' : ''}" style={`width: ${memPct}%`}></div>
        </div>
        <p class="text-[10.5px] text-surface-500 font-mono mt-0.5">{memPct}% of {formatBytes(workingSet)}</p>
      </div>
    </div>

    <!-- Cache, Speculation, Batching Bars -->
    <div class="grid grid-cols-1 md:grid-cols-3 gap-3">
      <div class="rounded-xl border border-[var(--paper-border)] p-3.5 space-y-2">
        <div class="flex items-center justify-between text-xs">
          <span class="font-semibold">Prefix Cache Hit Rate</span>
          <span class="font-mono tabular-nums font-medium">{pcHitRate.toFixed(1)}%</span>
        </div>
        <div class="progress-bar h-2">
          <div class="progress-bar-fill" style={`width: ${Math.min(100, Math.round(pcHitRate))}%`}></div>
        </div>
        <div class="grid grid-cols-2 gap-2 text-[11px] font-mono text-surface-500">
          <div>RAM: {pcRamHits} hits · {formatBytes(pcRamBytes)}</div>
          <div>SSD: {pcSsdHits} hits · {formatBytes(pcSsdBytes)}</div>
        </div>
      </div>

      <div class="rounded-xl border border-[var(--paper-border)] p-3.5 space-y-2">
        <div class="flex items-center justify-between text-xs">
          <span class="font-semibold">Speculative Acceptance</span>
          <span class="font-mono tabular-nums font-medium">{specDrafted > 0 ? `${specRate.toFixed(1)}%` : '—'}</span>
        </div>
        <div class="progress-bar h-2">
          <div class="progress-bar-fill bg-emerald-500" style={`width: ${Math.min(100, Math.round(specRate))}%`}></div>
        </div>
        <p class="text-[11px] font-mono text-surface-500">
          {specAccepted} accepted / {specDrafted} drafted · {specReplayed} replayed
        </p>
      </div>

      <div class="rounded-xl border border-[var(--paper-border)] p-3.5 space-y-2">
        <div class="flex items-center justify-between text-xs">
          <span class="font-semibold">Continuous Batching</span>
          <span class="badge-neutral font-mono text-[10px]">{cb?.enabled ? `${cbSlots}/${cbMaxSlots} slots` : 'Single'}</span>
        </div>
        <div class="progress-bar h-2">
          <div class="progress-bar-fill-accent" style={`width: ${pct(cbSlots, cbMaxSlots)}%`}></div>
        </div>
        <p class="text-[11px] font-mono text-surface-500">
          {cbQueued} queued · {num(m?.registered_adapters)} adapter(s)
          {#if m?.active_adapter} · active {String(m.active_adapter)}{/if}
        </p>
      </div>
    </div>

    {#if moe && (num(moe.expert_hits) > 0 || num(moe.expert_misses) > 0 || moeCapacity > 0)}
      <div class="rounded-xl border border-[var(--paper-border)] p-3.5 flex flex-wrap items-center justify-between gap-3 text-xs">
        <div class="flex items-center gap-2">
          <span class="font-semibold">MoE Expert Cache</span>
          <span class="badge-warning font-mono">{moeHitRate.toFixed(1)}% hit</span>
        </div>
        <span class="font-mono text-surface-500">
          {num(moe.resident_count)} resident ({formatBytes(moeResident)} / {formatBytes(moeCapacity)})
        </span>
      </div>
    {/if}

    <!-- Bounded Recent Request Stream -->
    <div class="rounded-xl border border-[var(--paper-border)] overflow-hidden">
      <div class="flex items-center justify-between px-4 py-2.5 border-b border-[var(--paper-border)] bg-[var(--paper-card-muted)]/50">
        <h3 class="text-xs font-semibold uppercase tracking-wider text-surface-500">Recent Requests</h3>
        <span class="font-mono text-[11px] text-surface-500">{recentRequests.length} shown</span>
      </div>
      {#if recentRequests.length === 0}
        <p class="p-4 text-xs text-surface-500">No completed requests recorded yet.</p>
      {:else}
        <div class="overflow-x-auto">
          <table class="w-full text-xs font-mono tabular-nums">
            <thead class="text-left text-[11px] text-surface-500 border-b border-[var(--paper-border)]">
              <tr>
                <th class="px-3 py-2 font-medium">ID</th>
                <th class="px-3 py-2 font-medium">Status</th>
                <th class="px-3 py-2 font-medium text-right">Prompt (Cached)</th>
                <th class="px-3 py-2 font-medium text-right">Compl.</th>
                <th class="px-3 py-2 font-medium text-right">TTFT</th>
                <th class="px-3 py-2 font-medium text-right">Total</th>
                <th class="px-3 py-2 font-medium text-right">tok/s</th>
                <th class="px-3 py-2 font-medium text-right">Spec</th>
              </tr>
            </thead>
            <tbody class="divide-y divide-[var(--paper-border)]">
              {#each recentRequests as req (req.id)}
                <tr class="hover:bg-[var(--paper-card-muted)]/40">
                  <td class="px-3 py-2">{req.id}</td>
                  <td class="px-3 py-2"><span class={req.status === 'completed' ? 'badge-success text-[10px]' : 'badge-warning text-[10px]'}>{req.status}</span></td>
                  <td class="px-3 py-2 text-right">{req.prompt_tokens} <span class="opacity-60">({req.cached_tokens})</span></td>
                  <td class="px-3 py-2 text-right">{req.completion_tokens}</td>
                  <td class="px-3 py-2 text-right">{num(req.ttft_ms).toFixed(0)} ms</td>
                  <td class="px-3 py-2 text-right">{num(req.total_ms).toFixed(0)} ms</td>
                  <td class="px-3 py-2 text-right font-semibold">{num(req.tokens_per_second).toFixed(1)}</td>
                  <td class="px-3 py-2 text-right">{num(req.spec_drafted) > 0 ? `${req.spec_accepted}/${req.spec_drafted}` : '—'}</td>
                </tr>
              {/each}
            </tbody>
          </table>
        </div>
      {/if}
    </div>
  </div>
{/if}
