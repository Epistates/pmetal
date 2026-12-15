<script lang="ts">
  import { onMount } from 'svelte';
  import {
    errorMessage,
    getClusterStatus,
    previewClusterPlacement,
  } from '#lib/api.js';
  import { modelMatchesAccepts } from '#lib/forms.js';
  import { deviceStore, modelsStore } from '#lib/stores.svelte.js';

  let discover = $state(false);
  let loadingStatus = $state(false);
  let statusError = $state<string | null>(null);
  let statusJson = $state<Record<string, unknown> | null>(null);

  let modelRef = $state('');
  let layers = $state<number | null>(null);
  let weightGb = $state<number | null>(null);
  let kvGb = $state<number | null>(null);
  let placing = $state(false);
  let placeError = $state<string | null>(null);
  let placementJson = $state<Record<string, unknown> | null>(null);

  const compatibleModels = $derived(
    modelsStore.models.filter((m) => modelMatchesAccepts(m, 'causal_or_vlm')),
  );

  async function refreshStatus() {
    loadingStatus = true;
    statusError = null;
    try {
      statusJson = await getClusterStatus(discover);
    } catch (e) {
      statusError = errorMessage(e);
    } finally {
      loadingStatus = false;
    }
  }

  async function computePlacement(e: Event) {
    e.preventDefault();
    placing = true;
    placeError = null;
    try {
      placementJson = await previewClusterPlacement({
        model: modelRef.trim() || null,
        layers: layers ?? null,
        weight_gb: weightGb ?? null,
        kv_gb: kvGb ?? null,
      });
    } catch (err) {
      placeError = errorMessage(err);
    } finally {
      placing = false;
    }
  }

  onMount(() => {
    void refreshStatus();
  });
</script>

<div class="space-y-6">
  <div class="flex flex-wrap items-center justify-between gap-3">
    <div>
      <h1 class="text-2xl font-bold text-surface-900 dark:text-surface-100">Distributed Cluster</h1>
      <p class="text-surface-500 dark:text-surface-400 mt-1">
        Inspect Thunderbolt 5 RDMA topology, local node hardware, and pipeline/tensor shard placement.
      </p>
    </div>
    <a href="/run/cluster_up" class="btn-primary">Start Cluster Node</a>
  </div>

  {#if deviceStore.info}
    <div class="grid grid-cols-2 md:grid-cols-4 gap-4">
      <div class="card card-body">
        <p class="stat-label">Local GPU</p>
        <p class="text-base font-semibold mt-1">{deviceStore.info.gpu_name}</p>
      </div>
      <div class="card card-body">
        <p class="stat-label">Unified Memory</p>
        <p class="text-base font-semibold mt-1">{deviceStore.info.total_memory_formatted}</p>
      </div>
      <div class="card card-body">
        <p class="stat-label">RDMA Status</p>
        <p class="text-base font-semibold mt-1">{deviceStore.info.rdma_status}</p>
      </div>
      <div class="card card-body">
        <p class="stat-label">RDMA Interfaces</p>
        <p class="text-base font-semibold mt-1">
          {deviceStore.info.rdma_interfaces.length ? deviceStore.info.rdma_interfaces.join(', ') : 'None'}
        </p>
      </div>
    </div>
  {/if}

  <div class="grid grid-cols-1 gap-6 xl:grid-cols-2">
    <section class="card" aria-label="Cluster topology status">
      <div class="card-header flex flex-wrap items-center justify-between gap-2">
        <h2 class="font-semibold">Cluster Topology (`pmetal cluster status`)</h2>
        <div class="flex items-center gap-3">
          <label class="flex items-center gap-1.5 text-xs cursor-pointer">
            <input type="checkbox" class="rounded" bind:checked={discover} />
            <span>mDNS peer discovery</span>
          </label>
          <button type="button" class="btn-secondary btn-sm" disabled={loadingStatus} onclick={refreshStatus}>
            {loadingStatus ? 'Refreshing…' : 'Refresh'}
          </button>
        </div>
      </div>
      <div class="card-body">
        {#if statusError}
          <p role="alert" class="text-sm text-red-600 dark:text-red-400">{statusError}</p>
        {:else if statusJson}
          <pre class="max-h-96 overflow-auto rounded-lg bg-surface-900 p-3 font-mono text-xs text-surface-100 whitespace-pre-wrap">{JSON.stringify(statusJson, null, 2)}</pre>
        {:else if loadingStatus}
          <p class="text-sm text-surface-500">Checking local &amp; cluster interfaces…</p>
        {/if}
      </div>
    </section>

    <section class="card" aria-label="Shard placement planner">
      <div class="card-header">
        <h2 class="font-semibold">Placement Planner (`pmetal cluster preview`)</h2>
      </div>
      <form class="card-body space-y-4" onsubmit={computePlacement}>
        <div>
          <label class="label text-xs" for="cluster-model">Model (optional if manual sizes given)</label>
          <input
            id="cluster-model"
            type="text"
            class="input text-sm"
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
        <div class="grid grid-cols-3 gap-3">
          <div>
            <label class="label text-xs" for="cluster-layers">Layers</label>
            <input id="cluster-layers" type="number" min="1" class="input text-sm" placeholder="Auto" bind:value={layers} />
          </div>
          <div>
            <label class="label text-xs" for="cluster-weights">Weights (GB)</label>
            <input id="cluster-weights" type="number" step="0.1" min="0.1" class="input text-sm" placeholder="Auto" bind:value={weightGb} />
          </div>
          <div>
            <label class="label text-xs" for="cluster-kv">KV Cache (GB)</label>
            <input id="cluster-kv" type="number" step="0.1" min="0" class="input text-sm" placeholder="Auto" bind:value={kvGb} />
          </div>
        </div>
        {#if placeError}
          <p role="alert" class="text-sm text-red-600 dark:text-red-400">{placeError}</p>
        {/if}
        <button type="submit" class="btn-primary btn-sm" disabled={placing}>
          {placing ? 'Computing placement…' : 'Preview Placement'}
        </button>
        {#if placementJson}
          <pre class="max-h-72 overflow-auto rounded-lg bg-surface-900 p-3 font-mono text-xs text-surface-100 whitespace-pre-wrap">{JSON.stringify(placementJson, null, 2)}</pre>
        {/if}
      </form>
    </section>
  </div>
</div>
