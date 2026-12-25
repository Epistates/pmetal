<script lang="ts">
  import { page } from '$app/state';
  import { jobsStore } from '#lib/jobs.svelte.js';
  import JobMonitor from '#lib/components/JobMonitor.svelte';
  import { formatDuration, getStatusBadgeClass, stateLabel } from '#lib/utils.js';

  type Filter = 'all' | 'active' | 'finished';
  let filter = $state<Filter>('all');
  let query = $state('');
  let selectedId = $state<string | null>(null);

  const jobs = $derived(
    jobsStore.jobs.filter((j) => {
      const active = j.state === 'running' || j.state === 'stopping';
      if (![j.label, j.title, j.kind].some(t => t?.toLowerCase().includes(query.trim().toLowerCase()))) return false;
      return filter === 'all' || (filter === 'active' ? active : !active);
    }),
  );
  const selected = $derived(jobs.find(j => j.id === (selectedId ?? page.url.searchParams.get('id'))) ?? jobs[0]);

  const filters: { value: Filter; label: string }[] = [
    { value: 'all', label: 'All' },
    { value: 'active', label: 'Running' },
    { value: 'finished', label: 'Finished' },
  ];
</script>

<div class="space-y-6">
  <div class="flex flex-wrap items-center justify-between gap-3">
    <div>
      <h1 class="text-2xl font-bold text-surface-900 dark:text-surface-100">Jobs</h1>
      <p class="text-surface-500 dark:text-surface-400 mt-1">
        Jobs run across pages until you quit PMetal.
      </p>
    </div>
    <div class="flex gap-1" role="group" aria-label="Show">
      {#each filters as f}
        <button
          type="button"
          class={filter === f.value ? 'btn-primary btn-sm' : 'btn-secondary btn-sm'}
          aria-pressed={filter === f.value}
          onclick={() => (filter = f.value)}
        >
          {f.label}
        </button>
      {/each}
    </div>
  </div>

  {#if !jobsStore.loaded}
    <p class="text-surface-500" role="status">Loading…</p>
  {:else if jobsStore.error}
    <div class="card card-body text-red-700 dark:text-red-300" role="alert">
      The job list could not be read: {jobsStore.error}
      <button class="btn-secondary btn-sm mt-3" onclick={() => jobsStore.refresh()}>Try again</button>
    </div>
  {:else if jobsStore.jobs.length === 0}
    <div class="card card-body text-center">
      <p class="font-medium text-surface-800 dark:text-surface-200">No jobs yet.</p>
      <p class="mt-1 text-sm text-surface-500">
        Start a job from the sidebar to track progress here.
      </p>
    </div>
  {:else}
    <input class="input max-w-sm" type="search" aria-label="Search jobs" placeholder="Search jobs by model or task…" bind:value={query} />
    <div class="grid grid-cols-1 gap-6 lg:grid-cols-5">
      <div class="card lg:col-span-2 self-start">
        {#if jobs.length === 0}
          <p class="p-6 text-sm text-surface-500">No jobs match this filter.</p>
        {:else}
          <ul class="divide-y divide-surface-200 dark:divide-surface-700" aria-label="Jobs">
            {#each jobs as job (job.id)}
              <li>
                <button
                  type="button"
                  class={selected?.id === job.id
                    ? 'flex w-full items-center justify-between gap-3 px-4 py-3 text-left bg-primary-50 dark:bg-primary-900/20 hover:bg-primary-100/70 dark:hover:bg-primary-900/30'
                    : 'flex w-full items-center justify-between gap-3 px-4 py-3 text-left hover:bg-surface-50 dark:hover:bg-surface-700/40'}
                  aria-current={selected?.id === job.id ? 'true' : undefined}
                  onclick={() => (selectedId = job.id)}
                >
                  <span class="min-w-0">
                    <span class="block truncate text-sm font-medium text-surface-900 dark:text-surface-100">
                      {job.label}{job.title ? ` · ${job.title}` : ''}
                    </span>
                    <span class="block text-xs text-surface-500">
                      {new Date(job.started_at).toLocaleString()} · {formatDuration(job.elapsed_seconds)}
                      {#if job.progress !== null}· {Math.round(job.progress * 100)}%{/if}
                    </span>
                  </span>
                  <span class={getStatusBadgeClass(job.state)}>{stateLabel(job.state)}</span>
                </button>
              </li>
            {/each}
          </ul>
        {/if}
      </div>

      <div class="lg:col-span-3 min-w-0">
        {#if selected}
          {#key selected.id}
            <JobMonitor job={selected} onremoved={() => (selectedId = null)} />
          {/key}
        {:else}
          <div class="card card-body text-center text-surface-500">Choose a job to see its progress and output.</div>
        {/if}
      </div>
    </div>
  {/if}
</div>
