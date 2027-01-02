<script lang="ts">
  import { page } from '$app/state';
  import { jobsStore } from '#lib/jobs.svelte.js';
  import JobMonitor from '#lib/components/JobMonitor.svelte';
  import SplitPane from '#lib/components/SplitPane.svelte';
  import { formatDuration, getStatusBadgeClass, stateLabel } from '#lib/utils.js';

  type Filter = 'all' | 'active' | 'finished';
  let filter = $state<Filter>('all');
  let query = $state('');
  let selectedId = $state<string | null>(null);

  const jobs = $derived(
    jobsStore.jobs.filter((j) => {
      const active = j.state === 'running' || j.state === 'stopping';
      if (![j.label, j.title, j.kind].some((t) => t?.toLowerCase().includes(query.trim().toLowerCase()))) return false;
      return filter === 'all' || (filter === 'active' ? active : !active);
    }),
  );
  const selected = $derived(
    jobs.find((j) => j.id === (selectedId ?? page.url.searchParams.get('id'))) ?? jobs[0],
  );

  const filters: { value: Filter; label: string }[] = [
    { value: 'all', label: 'All' },
    { value: 'active', label: 'Running' },
    { value: 'finished', label: 'Finished' },
  ];
</script>

<div class="space-y-6">
  <div class="flex flex-wrap items-center justify-between gap-3">
    <div>
      <h1 class="text-3xl font-semibold">Jobs</h1>
      <p class="mt-1">Jobs run across pages until you quit PMetal.</p>
    </div>
    <div class="flex gap-1" role="group" aria-label="Show">
      {#each filters as f (f.value)}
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
    <div class="card card-body text-rose-700 dark:text-rose-300" role="alert">
      The job list could not be read: {jobsStore.error}
      <button type="button" class="btn-secondary btn-sm mt-3" onclick={() => jobsStore.refresh()}>Try again</button>
    </div>
  {:else if jobsStore.jobs.length === 0}
    <div class="card card-body text-center py-10">
      <p class="font-medium text-[var(--ink-primary)]">No jobs yet.</p>
      <p class="mt-1 text-sm text-surface-500">Start a job from the sidebar to track progress and charts here.</p>
    </div>
  {:else}
    <input class="input max-w-sm" type="search" aria-label="Search jobs" placeholder="Search jobs by model or task…" bind:value={query} />

    <SplitPane initialPercent={38} minPercent={26} maxPercent={58} persistKey="pmetal.split.jobs" label="Resize jobs list and monitor">
      {#snippet primary()}
        <div class="card overflow-hidden">
          {#if jobs.length === 0}
            <p class="p-6 text-sm text-surface-500">No jobs match this filter.</p>
          {:else}
            <ul class="divide-y divide-[var(--paper-border)]" aria-label="Jobs">
              {#each jobs as job (job.id)}
                <li>
                  <button
                    type="button"
                    class={selected?.id === job.id
                      ? 'flex w-full items-center justify-between gap-3 px-4 py-3 text-left bg-[var(--teal-soft)]'
                      : 'flex w-full items-center justify-between gap-3 px-4 py-3 text-left hover:bg-[var(--paper-card-muted)]/60'}
                    aria-current={selected?.id === job.id ? 'true' : undefined}
                    onclick={() => (selectedId = job.id)}
                  >
                    <span class="min-w-0">
                      <span class="block truncate text-sm font-medium">{job.label}{job.title ? ` · ${job.title}` : ''}</span>
                      <span class="block text-xs font-mono tabular-nums text-surface-500">
                        {new Date(job.started_at).toLocaleString()} · {formatDuration(job.elapsed_seconds)}
                        {#if job.progress !== null} · {Math.round(job.progress * 100)}%{/if}
                      </span>
                    </span>
                    <span class={getStatusBadgeClass(job.state)}>{stateLabel(job.state)}</span>
                  </button>
                </li>
              {/each}
            </ul>
          {/if}
        </div>
      {/snippet}

      {#snippet secondary()}
        {#if selected}
          {#key selected.id}
            <JobMonitor job={selected} onremoved={() => (selectedId = null)} />
          {/key}
        {:else}
          <div class="card card-body text-center text-surface-500">Choose a job to see its progress and output.</div>
        {/if}
      {/snippet}
    </SplitPane>
  {/if}
</div>
