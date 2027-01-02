<script lang="ts">
  import { onMount } from 'svelte';
  import {
    errorMessage,
    getClusterRdma,
    getClusterStatus,
    planClusterShards,
    type ClusterRdmaReport,
  } from '#lib/api.js';
  import { modelMatchesAccepts } from '#lib/forms.js';
  import { deviceStore, modelsStore } from '#lib/stores.svelte.js';
  import { formatBytes } from '#lib/utils.js';

  let discover = $state(false);
  let loadingStatus = $state(false);
  let statusError = $state<string | null>(null);
  let rdmaReport = $state<ClusterRdmaReport | null>(null);
  let statusJson = $state<Record<string, unknown> | null>(null);

  let modelRef = $state('');
  let peersInput = $state('');
  let memoryGb = $state<number | null>(null);
  let placing = $state(false);
  let placeError = $state<string | null>(null);
  let planResult = $state<unknown>(null);

  const compatibleModels = $derived(
    modelsStore.models.filter((m) => modelMatchesAccepts(m, 'causal_or_vlm')),
  );

  async function refreshStatus() {
    loadingStatus = true;
    statusError = null;
    const [rdma, status] = await Promise.allSettled([
      getClusterRdma(),
      getClusterStatus(discover),
    ]);
    if (rdma.status === 'fulfilled') rdmaReport = rdma.value;
    if (status.status === 'fulfilled') statusJson = status.value;
    if (rdma.status === 'rejected' && status.status === 'rejected') {
      statusError = errorMessage(rdma.reason);
    }
    loadingStatus = false;
  }

  async function computePlan(e: Event) {
    e.preventDefault();
    if (!modelRef.trim()) return;
    placing = true;
    placeError = null;
    planResult = null;
    const peers = peersInput
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
    try {
      planResult = await planClusterShards({
        model: modelRef.trim(),
        peers: peers.length > 0 ? peers : null,
        memoryGb: memoryGb ?? null,
      });
    } catch (err) {
      placeError = errorMessage(err);
    } finally {
      placing = false;
    }
  }

  const rdmaEntries = $derived.by(() => {
    const raw = rdmaReport?.data ?? statusJson;
    if (!raw || typeof raw !== 'object') return [] as Array<{ key: string; value: string }>;
    return Object.entries(raw as Record<string, unknown>)
      .filter(([, v]) => v !== null && v !== undefined && typeof v !== 'object')
      .map(([k, v]) => ({ key: k.replace(/_/g, ' '), value: String(v) }));
  });

  const rdmaInterfaces = $derived.by(() => {
    const rdmaObj = (rdmaReport?.data ?? null) as Record<string, unknown> | null;
    const capsObj = (rdmaObj?.capabilities && typeof rdmaObj.capabilities === 'object'
      ? rdmaObj.capabilities
      : null) as Record<string, unknown> | null;
    const raw = rdmaObj ?? statusJson;
    const nonEmptyArray = (...candidates: unknown[]) =>
      candidates.find((c): c is unknown[] => Array.isArray(c) && c.length > 0) ?? [];
    const arr = nonEmptyArray(
      capsObj?.rdma_interfaces,
      statusJson?.local_interfaces,
      raw?.interfaces,
      raw?.rdma_interfaces,
      raw?.peers,
    );
    return arr.map((item) =>
      typeof item === 'object' && item !== null ? (item as Record<string, unknown>) : { name: String(item) },
    );
  });

  const planPayload = $derived.by((): Record<string, unknown> | null => {
    if (!planResult || typeof planResult !== 'object') return null;
    const obj = planResult as Record<string, unknown>;
    return (obj.data && typeof obj.data === 'object' ? obj.data : obj) as Record<string, unknown>;
  });

  interface ShardBar {
    node: string;
    layersLabel: string;
    detailLabel: string;
    sharePct: number;
    color: string;
  }

  const BAR_COLORS = ['bg-teal-600', 'bg-amber-500', 'bg-emerald-600', 'bg-sky-600', 'bg-rose-500'];

  const shardBars = $derived.by((): ShardBar[] => {
    const payload = planPayload;
    if (!payload) return [];
    const nestedPlan =
      payload.plan && typeof payload.plan === 'object'
        ? (payload.plan as Record<string, unknown>)
        : null;
    const rawList =
      nestedPlan?.stages ??
      payload.shards ??
      payload.nodes ??
      payload.assignments ??
      payload.placements;
    if (!Array.isArray(rawList) || rawList.length === 0) return [];
    const countFor = (r: Record<string, unknown>) =>
      typeof r.layer_count === 'number'
        ? r.layer_count
        : typeof r.layer_end === 'number' && typeof r.layer_start === 'number'
          ? r.layer_end - r.layer_start
          : typeof r.end_layer === 'number' && typeof r.start_layer === 'number'
            ? r.end_layer - r.start_layer
            : typeof r.layers === 'number'
              ? r.layers
              : 1;
    const totalLayers = rawList.reduce((acc, s) => acc + Math.max(1, countFor((s ?? {}) as Record<string, unknown>)), 0);
    return rawList.map((raw, i) => {
      const r = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>;
      const count = countFor(r);
      const start = typeof r.layer_start === 'number' ? r.layer_start : typeof r.start_layer === 'number' ? r.start_layer : null;
      const end = typeof r.layer_end === 'number' ? r.layer_end : typeof r.end_layer === 'number' ? r.end_layer : null;
      const range =
        start !== null && end !== null
          ? `Layers ${start}–${end - 1} (${count})`
          : `${count} layer(s)`;
      const parts: string[] = [];
      if (typeof r.chip_name === 'string' && r.chip_name) parts.push(r.chip_name);
      if (typeof r.weight_bytes === 'number') parts.push(`${formatBytes(r.weight_bytes)} wt`);
      else if (typeof r.memory_gb === 'number') parts.push(`${r.memory_gb.toFixed(1)} GB`);
      else if (typeof r.weight_gb === 'number') parts.push(`${r.weight_gb.toFixed(1)} GB`);
      if (typeof r.kv_bytes === 'number') parts.push(`${formatBytes(r.kv_bytes)} KV`);
      if (typeof r.headroom_bytes === 'number') parts.push(`${formatBytes(r.headroom_bytes)} free`);
      if (typeof r.estimated_tok_s === 'number') parts.push(`${r.estimated_tok_s.toFixed(1)} tok/s`);
      return {
        node: String(r.node_id ?? r.node ?? r.peer ?? r.host ?? r.id ?? `Node ${i + 1}`),
        layersLabel: range,
        detailLabel: parts.join(' · '),
        sharePct: totalLayers > 0 ? Math.max(6, Math.round((Math.max(1, count) / totalLayers) * 100)) : 100,
        color: BAR_COLORS[i % BAR_COLORS.length],
      };
    });
  });

  const previewCards = $derived.by(() => {
    const payload = planPayload;
    if (!payload || !Array.isArray(payload.previews)) return [];
    return payload.previews.map((raw, i) => {
      const p = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>;
      const plan = (p.plan && typeof p.plan === 'object' ? p.plan : {}) as Record<string, unknown>;
      return {
        key: `${String(p.backend ?? 'mode')}-${i}`,
        backend: String(p.backend ?? `Candidate ${i + 1}`),
        fits: Boolean(plan.fits),
        tps: typeof p.estimated_decode_tps === 'number' ? p.estimated_decode_tps : null,
        ssdLayers: typeof p.ssd_stream_layers === 'number' ? p.ssd_stream_layers : 0,
        refusal: typeof p.refusal_reason === 'string' ? p.refusal_reason : null,
      };
    });
  });

  const layerStreamPlan = $derived.by(() => {
    const payload = planPayload;
    if (!payload?.layer_stream_plan || typeof payload.layer_stream_plan !== 'object') return null;
    const ls = payload.layer_stream_plan as Record<string, unknown>;
    return {
      fits: Boolean(ls.fits),
      resident: typeof ls.resident_layers === 'number' ? ls.resident_layers : 0,
      streamed: typeof ls.streamed_layers === 'number' ? ls.streamed_layers : 0,
      peakBytes: typeof ls.peak_ram_bytes === 'number' ? ls.peak_ram_bytes : 0,
    };
  });

  const planSummary = $derived.by(() => {
    const payload = planPayload;
    if (!payload) return [] as Array<{ label: string; value: string }>;
    const out: Array<{ label: string; value: string }> = [];
    for (const [k, v] of Object.entries(payload)) {
      if (v !== null && v !== undefined && typeof v !== 'object') {
        out.push({ label: k.replace(/_/g, ' '), value: String(v) });
      }
    }
    const nestedPlan =
      payload.plan && typeof payload.plan === 'object'
        ? (payload.plan as Record<string, unknown>)
        : null;
    if (nestedPlan) {
      if (typeof nestedPlan.estimated_bottleneck_tok_s === 'number') {
        out.push({ label: 'est bottleneck', value: `${nestedPlan.estimated_bottleneck_tok_s.toFixed(2)} tok/s` });
      }
      if (Array.isArray(nestedPlan.ring_order) && nestedPlan.ring_order.length > 0) {
        out.push({ label: 'ring order', value: nestedPlan.ring_order.map(String).join(' → ') });
      }
    }
    return out;
  });

  onMount(() => {
    void refreshStatus();
  });
</script>

<div class="space-y-6">
  <div class="flex flex-wrap items-center justify-between gap-3">
    <div>
      <h1 class="text-3xl font-semibold">Distributed Cluster</h1>
      <p class="mt-1">Inspect Thunderbolt 5 RDMA readiness and plan heterogeneous shard placement across Macs.</p>
    </div>
    <a href="/run/cluster_up" class="btn-primary">Start Cluster Node</a>
  </div>

  {#if deviceStore.info}
    <div class="grid grid-cols-2 md:grid-cols-4 gap-4">
      <div class="card card-body">
        <p class="stat-label">Local GPU</p>
        <p class="text-sm font-semibold mt-1 break-words">{deviceStore.info.gpu_name}</p>
      </div>
      <div class="card card-body">
        <p class="stat-label">Unified Memory</p>
        <p class="text-sm font-semibold font-mono mt-1">{deviceStore.info.total_memory_formatted}</p>
      </div>
      <div class="card card-body">
        <p class="stat-label">RDMA Status</p>
        <p class="text-sm font-semibold mt-1 break-words">{deviceStore.info.rdma_status}</p>
      </div>
      <div class="card card-body">
        <p class="stat-label">RDMA Interfaces</p>
        <p class="text-sm font-semibold font-mono mt-1 break-words">
          {deviceStore.info.rdma_interfaces.length ? deviceStore.info.rdma_interfaces.join(', ') : 'None'}
        </p>
      </div>
    </div>
  {/if}

  <div class="grid grid-cols-1 gap-6 lg:grid-cols-2">
    <section class="card" aria-label="RDMA and cluster topology">
      <div class="card-header flex flex-wrap items-center justify-between gap-2">
        <h2 class="font-semibold">RDMA &amp; Topology</h2>
        <div class="flex items-center gap-3">
          <label class="flex items-center gap-1.5 text-xs cursor-pointer">
            <input type="checkbox" class="rounded" bind:checked={discover} />
            <span>mDNS discovery</span>
          </label>
          <button type="button" class="btn-secondary btn-sm" disabled={loadingStatus} onclick={refreshStatus}>
            {loadingStatus ? 'Checking…' : 'Refresh'}
          </button>
        </div>
      </div>
      <div class="card-body space-y-4">
        {#if statusError}
          <p role="alert" class="text-sm text-rose-700 dark:text-rose-400">{statusError}</p>
        {:else if loadingStatus && !rdmaReport && !statusJson}
          <p class="text-sm text-surface-500" role="status">Probing RDMA interfaces &amp; peers…</p>
        {:else}
          {#if rdmaEntries.length > 0}
            <dl class="grid grid-cols-2 gap-2.5 text-xs">
              {#each rdmaEntries as entry (entry.key)}
                <div class="rounded-lg border border-[var(--paper-border)] bg-[var(--paper-card-muted)]/60 p-2.5">
                  <dt class="text-[10.5px] uppercase tracking-wide text-surface-500">{entry.key}</dt>
                  <dd class="font-mono font-medium mt-0.5 break-all">{entry.value}</dd>
                </div>
              {/each}
            </dl>
          {/if}
          {#if rdmaInterfaces.length > 0}
            <div class="space-y-2">
              <p class="section-title mb-1">Interfaces &amp; Peers</p>
              {#each rdmaInterfaces as iface, idx (idx)}
                <div class="rounded-lg border border-[var(--paper-border)] p-3 flex items-center justify-between gap-2 text-xs">
                  <div class="min-w-0">
                    <p class="font-mono font-semibold truncate">{String(iface.name ?? iface.host ?? iface.id ?? `Link ${idx + 1}`)}</p>
                    {#if iface.kind || iface.address || iface.ip || iface.speed || Array.isArray(iface.addrs)}
                      <p class="text-surface-500 font-mono mt-0.5 break-all">
                        {[
                          iface.kind,
                          Array.isArray(iface.addrs) ? iface.addrs.map(String).join(', ') : null,
                          iface.address ?? iface.ip,
                          iface.speed,
                        ].filter(Boolean).join(' · ')}
                      </p>
                    {/if}
                  </div>
                  <span class={iface.up === false || iface.status === 'down' ? 'badge-warning' : 'badge-success'}>
                    {String(iface.status ?? (iface.up === false ? 'Down' : 'Ready'))}
                  </span>
                </div>
              {/each}
            </div>
          {:else if rdmaReport?.output}
            <p class="text-xs font-mono text-surface-500 whitespace-pre-wrap rounded-lg border border-[var(--paper-border)] bg-[var(--paper-card-muted)]/50 p-3">
              {rdmaReport.output}
            </p>
          {/if}
        {/if}
      </div>
    </section>

    <section class="card" aria-label="Heterogeneous shard placement planner">
      <div class="card-header">
        <h2 class="font-semibold">Shard Placement Planner</h2>
      </div>
      <form class="card-body space-y-4" onsubmit={computePlan}>
        <div>
          <label class="label" for="cluster-model">Model</label>
          <input
            id="cluster-model"
            type="text"
            class="input font-mono text-xs"
            list="cluster-models"
            placeholder="Qwen/Qwen3-32B or local path"
            bind:value={modelRef}
          />
          <datalist id="cluster-models">
            {#each compatibleModels as m (m.reference)}
              <option value={m.reference}>{m.id} ({m.size_formatted})</option>
            {/each}
          </datalist>
        </div>
        <div class="grid grid-cols-1 sm:grid-cols-3 gap-3">
          <div class="sm:col-span-2">
            <label class="label" for="cluster-peers">Peers (csv, optional)</label>
            <input id="cluster-peers" type="text" class="input font-mono text-xs" placeholder="studio:M4-Max:128, mini:M4-Pro:64" bind:value={peersInput} />
          </div>
          <div>
            <label class="label" for="cluster-mem">Memory / node (GB)</label>
            <input id="cluster-mem" type="number" step="1" min="4" class="input font-mono text-xs" placeholder="Auto" bind:value={memoryGb} />
          </div>
        </div>
        {#if placeError}
          <p role="alert" class="text-sm text-rose-700 dark:text-rose-400">{placeError}</p>
        {/if}
        <button type="submit" class="btn-primary btn-sm" disabled={placing || !modelRef.trim()}>
          {placing ? 'Planning shards…' : 'Plan Shards'}
        </button>

        {#if shardBars.length > 0}
          <div class="space-y-3 pt-2 border-t border-[var(--paper-border)]">
            <div class="flex h-6 w-full overflow-hidden rounded-lg border border-[var(--paper-border)]" role="img" aria-label="Cluster shard distribution">
              {#each shardBars as bar (bar.node)}
                <div
                  class="{bar.color} flex items-center justify-center text-[10px] font-mono font-semibold text-white truncate px-1"
                  style={`width: ${bar.sharePct}%`}
                  title={`${bar.node}: ${bar.layersLabel}`}
                >
                  {bar.sharePct}%
                </div>
              {/each}
            </div>
            <div class="space-y-2">
              {#each shardBars as bar (bar.node)}
                <div class="rounded-lg border border-[var(--paper-border)] bg-[var(--paper-card-muted)]/50 px-3 py-2 space-y-0.5 text-xs">
                  <div class="flex items-center justify-between gap-2">
                    <div class="flex items-center gap-2 min-w-0">
                      <span class="size-2.5 rounded-full shrink-0 {bar.color}" aria-hidden="true"></span>
                      <span class="font-mono font-semibold truncate">{bar.node}</span>
                    </div>
                    <span class="font-mono text-[11px] font-medium text-[var(--ink-primary)] shrink-0">{bar.layersLabel}</span>
                  </div>
                  {#if bar.detailLabel}
                    <p class="font-mono text-[11px] text-surface-500 pl-4">{bar.detailLabel}</p>
                  {/if}
                </div>
              {/each}
            </div>
          </div>
        {/if}

        {#if previewCards.length > 0}
          <div class="space-y-2 pt-2 border-t border-[var(--paper-border)]">
            <p class="section-title mb-1">Placement Candidates</p>
            {#each previewCards as card (card.key)}
              <div class="rounded-lg border border-[var(--paper-border)] bg-[var(--paper-card-muted)]/50 px-3 py-2 text-xs space-y-1">
                <div class="flex items-center justify-between gap-2">
                  <span class="font-mono font-semibold">{card.backend}</span>
                  <span class={card.fits ? 'badge-success text-[10px]' : 'badge-warning text-[10px]'}>
                    {card.fits ? 'Feasible' : 'Infeasible'}
                  </span>
                </div>
                <p class="font-mono text-surface-500">
                  {card.tps !== null ? `~${card.tps.toFixed(1)} tok/s` : '—'}
                  {#if card.ssdLayers > 0} · {card.ssdLayers} SSD-streamed layers{/if}
                </p>
                {#if card.refusal}
                  <p class="text-[11px] text-amber-800 dark:text-amber-300">{card.refusal}</p>
                {/if}
              </div>
            {/each}
          </div>
        {/if}

        {#if layerStreamPlan}
          <div class="rounded-lg border border-[var(--paper-border)] bg-[var(--paper-card-muted)]/60 px-3 py-2 text-xs flex flex-wrap items-center justify-between gap-2">
            <span class="font-semibold">Layer Streaming Plan</span>
            <span class="font-mono text-surface-500">
              {layerStreamPlan.resident} resident · {layerStreamPlan.streamed} streamed · peak {formatBytes(layerStreamPlan.peakBytes)}
            </span>
          </div>
        {/if}

        {#if planSummary.length > 0}
          <dl class="grid grid-cols-2 gap-2 text-xs pt-2">
            {#each planSummary as item (item.label)}
              <div class="rounded-lg border border-[var(--paper-border)] px-2.5 py-1.5">
                <dt class="text-[10.5px] uppercase text-surface-500">{item.label}</dt>
                <dd class="font-mono font-medium mt-0.5 break-all">{item.value}</dd>
              </div>
            {/each}
          </dl>
        {/if}
      </form>
    </section>
  </div>
</div>
