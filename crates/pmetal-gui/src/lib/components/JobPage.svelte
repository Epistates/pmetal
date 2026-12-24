<script lang="ts">
  import { tick } from 'svelte';
  import { page } from '$app/state';
  import type { JobKey } from '#lib/api.js';
  import { errorMessage, issuesOf } from '#lib/api.js';
  import { configStore, formsStore, modelsStore } from '#lib/stores.svelte.js';
  import { jobsStore } from '#lib/jobs.svelte.js';
  import { defaultsOf, modelMatchesAccepts } from '#lib/forms.js';
  import { getStatusBadgeClass, stateLabel, formatDuration } from '#lib/utils.js';
  import SpecForm from './SpecForm.svelte';
  import JobMonitor from './JobMonitor.svelte';
  import ImageCompareSlider from './ImageCompareSlider.svelte';
  import { applyRecipe, recipesFor, type TrainingRecipe } from '#lib/recipes.js';

  interface Props {
    kind: JobKey;
  }

  let { kind }: Props = $props();

  const form = $derived(formsStore.get(kind));
  const jobs = $derived(jobsStore.of(kind));
  const binaryError = $derived(configStore.config?.pmetal_binary_error ?? null);

  let values = $state<Record<string, string>>({});
  let issues = $state<Record<string, string>>({});
  let formError = $state<string | null>(null);
  let submitting = $state(false);
  let selectedId = $state<string | null>(null);
  let activeRecipeId = $state<string | null>(null);
  let loadedKind = '';

  const recipes = $derived(recipesFor(kind));

  const selected = $derived(
    jobsStore.get(selectedId) ?? (selectedId === null ? (jobs[0] ?? null) : null),
  );
  const storageKey = $derived(`pmetal.form.${kind}`);

  // Start from the spec's defaults, then what this form was last started with,
  // then what the link that brought the person here asks for.
  $effect(() => {
    const current = form;
    if (!current || loadedKind === current.key) return;
    loadedKind = current.key;
    const next = defaultsOf(current);
    try {
      const saved = JSON.parse(localStorage.getItem(`pmetal.form.${current.key}`) ?? '{}');
      for (const f of current.fields) {
        if (typeof saved[f.name] === 'string') next[f.name] = saved[f.name];
      }
    } catch {
      // A damaged saved form is the defaults.
    }
    for (const [name, text] of page.url.searchParams) {
      if (name in next) next[name] = text;
    }
    const primaryModelField = current.fields.find((f) => f.input.type === 'model' && f.name === 'model');
    const accepts = primaryModelField?.accepts ?? null;
    const defaultModel = configStore.config?.default_model?.trim();
    if (defaultModel && primaryModelField && !next.model?.trim()) {
      const defaultCached = modelsStore.byReference(defaultModel);
      const allowsDefault = defaultCached
        ? modelMatchesAccepts(defaultCached, accepts)
        : !accepts || accepts === 'causal' || accepts === 'causal_or_vlm' || accepts === 'any_chat' || accepts === 'serve' || accepts === 'eval' || accepts === 'quantizable';
      if (allowsDefault) next.model = defaultModel;
    }
    if (primaryModelField && accepts && !next.model?.trim()) {
      const compatible = modelsStore.models.filter((m) => modelMatchesAccepts(m, accepts));
      if (compatible.length === 1) {
        next.model = compatible[0].reference;
      }
    }
    values = next;
    activeRecipeId = null;
    issues = {};
    formError = null;
    selectedId = null;
  });

  let appliedDefaultForKind = '';
  $effect(() => {
    if (!form || loadedKind !== form.key || appliedDefaultForKind === form.key) return;
    const primaryModelField = form.fields.find((f) => f.input.type === 'model' && f.name === 'model');
    if (!primaryModelField || values.model?.trim()) return;
    const accepts = primaryModelField.accepts ?? null;
    const defaultModel = configStore.config?.default_model?.trim();
    if (defaultModel) {
      const defaultCached = modelsStore.byReference(defaultModel);
      const allowsDefault = defaultCached
        ? modelMatchesAccepts(defaultCached, accepts)
        : !accepts || accepts === 'causal' || accepts === 'causal_or_vlm' || accepts === 'any_chat' || accepts === 'serve' || accepts === 'eval' || accepts === 'quantizable';
      if (allowsDefault) {
        appliedDefaultForKind = form.key;
        values.model = defaultModel;
        return;
      }
    }
    if (accepts) {
      const compatible = modelsStore.models.filter((m) => modelMatchesAccepts(m, accepts));
      if (compatible.length === 1) {
        appliedDefaultForKind = form.key;
        values.model = compatible[0].reference;
      }
    }
  });

  function chooseRecipe(recipe: TrainingRecipe) {
    if (!form) return;
    values = applyRecipe(form, recipe, values);
    activeRecipeId = recipe.id;
    formError = null;
    issues = {};
  }

  function extractFlagValue(command: string, flag: string): string | null {
    const escaped = flag.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const re = new RegExp(`(?:^|\\s)${escaped}\\s+(?:'([^']*)'|"([^"]*)"|(\\S+))`);
    const m = command.match(re);
    return m ? (m[1] ?? m[2] ?? m[3] ?? null) : null;
  }

  const selectedBeforePath = $derived(
    selected ? (extractFlagValue(selected.command, '--input') ?? values.input ?? '') : '',
  );
  const selectedAfterPath = $derived(
    selected ? (selected.result?.output_path ?? selected.output ?? values.output ?? '') : '',
  );

  async function submit(e: Event) {
    e.preventDefault();
    if (!form || submitting) return;
    submitting = true;
    formError = null;
    issues = {};
    try {
      const job = await jobsStore.start(kind, values as never);
      selectedId = job.id;
      try {
        localStorage.setItem(storageKey, JSON.stringify(values));
      } catch {
        // Not being able to remember the form is not worth failing the start.
      }
    } catch (err) {
      formError = errorMessage(err);
      issues = issuesOf(err);
      const first = Object.keys(issues)[0];
      if (first) {
        await tick();
        document.getElementById(`field-${first}`)?.focus();
      }
    } finally {
      submitting = false;
    }
  }
</script>

<div class="space-y-6">
  {#if !formsStore.loaded}
    <div class="flex items-center gap-3 text-surface-500" role="status">
      <div class="w-5 h-5 border-2 border-accent-500 border-t-transparent rounded-full animate-spin"></div>
      Loading…
    </div>
  {:else if !form}
    <div class="card card-body" role="alert">
      <p class="font-medium text-surface-900 dark:text-surface-100">This page is not available.</p>
      <p class="text-sm text-surface-500 mt-1">
        {formsStore.error ?? `This version of PMetal has no job called “${kind}”.`}
      </p>
    </div>
  {:else}
    <div>
      <h1 class="text-2xl font-bold text-surface-900 dark:text-surface-100">{form.label}</h1>
      <p class="text-surface-500 dark:text-surface-400 mt-1">{form.description}</p>
    </div>

    {#if binaryError}
      <div class="rounded-lg border border-amber-300 bg-amber-50 p-4 text-sm text-amber-900 dark:border-amber-700 dark:bg-amber-950/40 dark:text-amber-200" role="alert">
        {binaryError}
      </div>
    {/if}

    <div class="grid grid-cols-1 gap-6 xl:grid-cols-2">
      <form onsubmit={submit} class="card" aria-label={`${form.label} settings`}>
        <div class="card-body space-y-4">
          {#if recipes.length > 0}
            <div class="rounded-lg border border-surface-200 dark:border-surface-700 bg-surface-50/70 dark:bg-surface-900/40 p-3 space-y-2">
              <div class="flex items-center justify-between gap-2">
                <span class="text-xs font-semibold uppercase tracking-wide text-surface-600 dark:text-surface-300">
                  1-Click Recipes
                </span>
                {#if activeRecipeId}
                  {const activeRecipe = $derived(recipes.find((r) => r.id === activeRecipeId))}
                  {#if activeRecipe}
                    <span class="text-xs text-surface-500 dark:text-surface-400 truncate">
                      {activeRecipe.summary}
                    </span>
                  {/if}
                {/if}
              </div>
              <div class="flex flex-wrap gap-2">
                {#each recipes as recipe (recipe.id)}
                  <button
                    type="button"
                    class={activeRecipeId === recipe.id
                      ? 'inline-flex items-center gap-1.5 rounded-lg border border-accent-500 bg-accent-50 dark:bg-accent-950/50 px-2.5 py-1.5 text-xs font-medium text-accent-700 dark:text-accent-300 transition-colors'
                      : 'inline-flex items-center gap-1.5 rounded-lg border border-surface-300 dark:border-surface-600 bg-white dark:bg-surface-800 px-2.5 py-1.5 text-xs font-medium text-surface-700 dark:text-surface-200 hover:border-accent-400 transition-colors'}
                    title={recipe.summary}
                    onclick={() => chooseRecipe(recipe)}
                  >
                    <span>{recipe.label}</span>
                    {#if recipe.badge}
                      <span class="rounded bg-surface-200/80 dark:bg-surface-700 px-1.5 py-0.5 text-[10px] font-semibold">
                        {recipe.badge}
                      </span>
                    {/if}
                  </button>
                {/each}
              </div>
            </div>
          {/if}
          <SpecForm {form} bind:values {issues} />
        </div>
        <div class="card-footer space-y-3">
          {#if formError}
            <p role="alert" class="text-sm text-red-600 dark:text-red-400">{formError}</p>
          {/if}
          <button type="submit" class="btn-primary w-full" disabled={submitting || !!binaryError}>
            {submitting ? 'Starting…' : `Start ${form.label.toLowerCase()}`}
          </button>
        </div>
      </form>

      <div class="space-y-4 min-w-0">
        {#if jobs.length > 0}
          <div class="card">
            <ul class="divide-y divide-surface-200 dark:divide-surface-700" aria-label="Runs">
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
                        {job.title || job.label}
                      </span>
                      <span class="block text-xs text-surface-500">
                        {new Date(job.started_at).toLocaleTimeString()} · {formatDuration(job.elapsed_seconds)}
                        {#if job.progress !== null}· {Math.round(job.progress * 100)}%{/if}
                      </span>
                    </span>
                    <span class={getStatusBadgeClass(job.state)}>{stateLabel(job.state)}</span>
                  </button>
                </li>
              {/each}
            </ul>
          </div>
        {/if}

        {#if selected}
          {#key selected.id}
            {#if kind === 'upscale' && selected.state === 'completed' && selectedBeforePath && selectedAfterPath}
              <ImageCompareSlider beforePath={selectedBeforePath} afterPath={selectedAfterPath} />
            {/if}
            <JobMonitor job={selected} onremoved={() => (selectedId = null)} />
          {/key}
        {:else}
          <div class="card card-body text-center text-surface-500">
            <p class="font-medium text-surface-700 dark:text-surface-300">Nothing has run here yet.</p>
            <p class="text-sm mt-1">
              Fill in the settings and start. Progress, output and the result appear here, and the
              run carries on if you leave this page.
            </p>
          </div>
        {/if}
      </div>
    </div>
  {/if}
</div>
