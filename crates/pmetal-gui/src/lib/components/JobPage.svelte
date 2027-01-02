<script lang="ts">
  import { tick } from 'svelte';
  import { page } from '$app/state';
  import type { JobKey, ModelProfile } from '#lib/api.js';
  import { errorMessage, issuesOf } from '#lib/api.js';
  import { configStore, formsStore, modelsStore } from '#lib/stores.svelte.js';
  import { jobsStore } from '#lib/jobs.svelte.js';
  import { defaultsOf, evaluateVisibleWhen, modelMatchesAccepts } from '#lib/forms.js';
  import { getStatusBadgeClass, stateLabel, formatDuration } from '#lib/utils.js';
  import {
    applyRecipe,
    filterRecipesByProfile,
    loadRecipesFor,
    recipesFor,
    type TrainingRecipe,
  } from '#lib/recipes.js';
  import SpecForm from './SpecForm.svelte';
  import JobMonitor from './JobMonitor.svelte';
  import ImageCompareSlider from './ImageCompareSlider.svelte';
  import SplitPane from './SplitPane.svelte';

  interface Props {
    kind: JobKey;
  }

  let { kind }: Props = $props();

  const form = $derived(formsStore.get(kind));
  const jobs = $derived(jobsStore.of(kind));
  const binaryError = $derived.by(() => {
    const config = configStore.config;
    if (config?.pmetal_binary_error) return config.pmetal_binary_error;
    const cli = config?.binary_info;
    if (form && cli?.subcommands.length && !cli.subcommands.includes(form.subcommand)) {
      return `${cli.path} (${cli.version ?? 'unknown version'}) does not include “${form.subcommand}”. Open the current PMetal app or set PMETAL_BIN to a full CLI build and restart.`;
    }
    return null;
  });

  let values = $state<Record<string, string>>({});
  let resolvedProfiles = $state<Record<string, ModelProfile | null>>({});
  let issues = $state<Record<string, string>>({});
  let formError = $state<string | null>(null);
  let submitting = $state(false);
  let selectedId = $state<string | null>(null);
  let activeRecipeId = $state<string | null>(null);
  let loadedKind = $state('');
  let remoteRecipes = $state<{ kind: string; list: TrainingRecipe[] } | null>(null);
  const allRecipes = $derived(
    remoteRecipes?.kind === kind ? remoteRecipes.list : [...recipesFor(kind)],
  );

  const primaryModelField = $derived(form?.fields.find((f) => f.input.type === 'model')?.name);
  const activeProfile = $derived(
    (primaryModelField ? resolvedProfiles[primaryModelField] : null) ??
      resolvedProfiles.target ??
      resolvedProfiles.student ??
      null,
  );
  const recipes = $derived(filterRecipesByProfile(allRecipes, activeProfile));

  const selected = $derived(
    jobsStore.get(selectedId) ?? (selectedId === null ? (jobs[0] ?? null) : null),
  );
  const storageKey = $derived(`pmetal.form.${kind}`);

  // Fetch canonical recipes from backend IPC with instant static fallback.
  $effect(() => {
    const targetKind = kind;
    let cancelled = false;
    void loadRecipesFor(targetKind).then((list) => {
      if (!cancelled) remoteRecipes = { kind: targetKind, list };
    });
    return () => {
      cancelled = true;
    };
  });

  // Start from defaults -> saved -> URL overrides.
  $effect(() => {
    const current = form;
    if (!current || loadedKind === current.key) return;
    const next = defaultsOf(current);
    try {
      const saved = JSON.parse(localStorage.getItem(`pmetal.form.${current.key}`) ?? '{}');
      for (const f of current.fields) {
        if (typeof saved[f.name] === 'string') next[f.name] = saved[f.name];
      }
    } catch {
      // Ignore damaged saved form.
    }
    for (const [name, text] of page.url.searchParams) {
      if (name in next) next[name] = text;
    }
    const modelField = current.fields.find((f) => f.input.type === 'model' && f.name === 'model');
    const accepts = modelField?.accepts ?? null;
    const defaultModel = configStore.config?.default_model?.trim();
    if (defaultModel && modelField && !next.model?.trim()) {
      const defaultCached = modelsStore.byReference(defaultModel);
      const allowsDefault = defaultCached
        ? modelMatchesAccepts(defaultCached, accepts)
        : !accepts ||
          ['causal', 'causal_or_vlm', 'any_chat', 'serve', 'eval', 'quantizable'].includes(accepts);
      if (allowsDefault) next.model = defaultModel;
    }
    if (modelField && accepts && !next.model?.trim()) {
      const compatible = modelsStore.models.filter((m) => modelMatchesAccepts(m, accepts));
      if (compatible.length === 1) next.model = compatible[0].reference;
    }
    values = next;
    resolvedProfiles = {};
    loadedKind = current.key;
    activeRecipeId = null;
    issues = {};
    formError = null;
    selectedId = null;
  });

  let appliedRecipeFromUrl = '';
  $effect(() => {
    const recipeParam = page.url.searchParams.get('recipe');
    if (!recipeParam || !form || loadedKind !== form.key || appliedRecipeFromUrl === `${form.key}:${recipeParam}`) {
      return;
    }
    const found = allRecipes.find((r) => r.id === recipeParam);
    if (found) {
      appliedRecipeFromUrl = `${form.key}:${recipeParam}`;
      chooseRecipe(found);
    }
  });

  let appliedDefaultForKind = '';
  $effect(() => {
    if (!form || loadedKind !== form.key || appliedDefaultForKind === form.key) return;
    const modelField = form.fields.find((f) => f.input.type === 'model' && f.name === 'model');
    if (!modelField || values.model?.trim()) return;
    const accepts = modelField.accepts ?? null;
    const defaultModel = configStore.config?.default_model?.trim();
    if (defaultModel) {
      const defaultCached = modelsStore.byReference(defaultModel);
      const allowsDefault = defaultCached
        ? modelMatchesAccepts(defaultCached, accepts)
        : !accepts ||
          ['causal', 'causal_or_vlm', 'any_chat', 'serve', 'eval', 'quantizable'].includes(accepts);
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

  const nextStepActions = $derived.by(() => {
    if (!selected || selected.state !== 'completed') return [];
    const out = selected.result?.output_path ?? selected.output ?? '';
    const model = selected.title || values.model || '';
    const q = (pairs: Record<string, string>) => {
      const p = new URLSearchParams();
      for (const [k, v] of Object.entries(pairs)) if (v.trim()) p.set(k, v.trim());
      return p.toString();
    };
    if (kind === 'train') {
      return [
        { label: 'Evaluate adapter', href: `/run/eval?${q({ model, lora: out })}` },
        { label: 'Fuse weights', href: `/run/fuse?${q({ model, lora: out })}` },
        { label: 'Chat / Compare A/B', href: `/inference?${q({ model, lora: out })}` },
      ];
    }
    if (kind === 'eval') {
      const lora = values.lora ?? '';
      return [
        { label: 'Fuse weights', href: `/run/fuse?${q({ model, lora })}` },
        { label: 'Quantize GGUF', href: `/run/quantize?${q({ model })}` },
        { label: 'Open in Chat', href: `/inference?${q({ model, lora })}` },
      ];
    }
    if (kind === 'fuse') {
      const target = out || model;
      return [
        { label: 'Quantize GGUF', href: `/run/quantize?${q({ model: target })}` },
        { label: 'Open in Chat', href: `/inference?${q({ model: target })}` },
      ];
    }
    if (kind === 'quantize') {
      const target = out || model;
      return [{ label: 'Open in Chat', href: `/inference?${q({ model: target })}` }];
    }
    return [];
  });

  async function submit(e: Event) {
    e.preventDefault();
    if (!form || submitting || binaryError) return;
    submitting = true;
    formError = null;
    issues = {};
    try {
      // Strip every field whose declarative visible_when predicate evaluates false.
      const submitted: Record<string, string> = {};
      for (const f of form.fields) {
        if (evaluateVisibleWhen(f.visible_when, values, resolvedProfiles)) {
          if (f.name in values) submitted[f.name] = values[f.name];
        }
      }
      const job = await jobsStore.start(kind, submitted as never);
      selectedId = job.id;
      try {
        localStorage.setItem(storageKey, JSON.stringify(values));
      } catch {
        // Ignore storage unavailability.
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
      <div class="w-5 h-5 border-2 border-teal-500 border-t-transparent rounded-full animate-spin"></div>
      Loading…
    </div>
  {:else if !form}
    <div class="card card-body" role="alert">
      <p class="font-medium">This page is not available.</p>
      <p class="text-sm text-surface-500 mt-1">
        {formsStore.error ?? `This version of PMetal has no job called “${kind}”.`}
      </p>
      {#if formsStore.error}
        <button type="button" class="btn-secondary mt-3" onclick={() => formsStore.load()}>Reload forms</button>
      {/if}
    </div>
  {:else}
    <div>
      <h1 class="text-3xl font-semibold">{form.label}</h1>
      <p class="mt-1">{form.description}</p>
    </div>

    {#if binaryError}
      <div class="rounded-xl border border-amber-300 bg-amber-50 p-4 text-sm text-amber-900 dark:border-amber-700 dark:bg-amber-950/40 dark:text-amber-200" role="alert">
        {binaryError}
      </div>
    {/if}

    <SplitPane initialPercent={50} minPercent={34} maxPercent={66} persistKey={`pmetal.split.job.${kind}`} label="Resize form and monitor">
      {#snippet primary()}
        <form onsubmit={submit} class="card" aria-label={`${form.label} settings`}>
          <div class="card-body space-y-4">
            {#if recipes.length > 0}
              <div class="rounded-xl border border-[var(--paper-border)] bg-[var(--paper-card-muted)]/60 p-3 space-y-2.5">
                <div class="flex items-center justify-between gap-2">
                  <span class="text-[11px] font-semibold uppercase tracking-wider text-surface-500">Presets</span>
                  {#if activeRecipeId}
                    {const activeRecipe = $derived(recipes.find((r) => r.id === activeRecipeId))}
                    {#if activeRecipe}
                      <span class="text-xs text-surface-500 truncate">{activeRecipe.summary}</span>
                    {/if}
                  {/if}
                </div>
                <div class="grid grid-cols-1 sm:grid-cols-2 gap-2">
                  {#each recipes as recipe (recipe.id)}
                    <button
                      type="button"
                      class={activeRecipeId === recipe.id
                        ? 'rounded-lg border border-[var(--teal-ring)] bg-[var(--teal-soft)] p-2.5 text-left transition-colors'
                        : 'rounded-lg border border-[var(--paper-border)] bg-[var(--paper-card)] p-2.5 text-left hover:border-[var(--teal-ring)] transition-colors'}
                      title={recipe.summary}
                      onclick={() => chooseRecipe(recipe)}
                    >
                      <div class="flex items-center justify-between gap-2">
                        <span class="text-xs font-semibold truncate">{recipe.label}</span>
                        {#if recipe.badge}
                          <span class={activeRecipeId === recipe.id ? 'badge-primary text-[10px]' : 'badge-neutral text-[10px]'}>
                            {recipe.badge}
                          </span>
                        {/if}
                      </div>
                      <p class="mt-1 text-[11px] text-surface-500 line-clamp-2">{recipe.summary}</p>
                    </button>
                  {/each}
                </div>
              </div>
            {/if}

            {#if loadedKind === form.key}
              <SpecForm {form} bind:values bind:resolvedProfiles {issues} />
            {/if}
          </div>

          <div class="card-footer space-y-3 sticky bottom-0 rounded-b-xl bg-[var(--paper-card)]">
            {#if formError}
              <p role="alert" class="text-sm text-rose-700 dark:text-rose-400">{formError}</p>
            {/if}
            <button type="submit" class="btn-primary w-full" disabled={loadedKind !== form.key || submitting || !!binaryError}>
              {submitting ? 'Starting…' : `Start ${form.label.toLowerCase()}`}
            </button>
          </div>
        </form>
      {/snippet}

      {#snippet secondary()}
        <div class="space-y-4 min-w-0">
          {#if jobs.length > 0}
            <div class="card overflow-hidden">
              <ul class="divide-y divide-[var(--paper-border)]" aria-label="Runs">
                {#each jobs as job (job.id)}
                  <li>
                    <button
                      type="button"
                      class={selected?.id === job.id
                        ? 'flex w-full items-center justify-between gap-3 px-4 py-3 text-left bg-[var(--teal-soft)]'
                        : 'flex w-full items-center justify-between gap-3 px-4 py-3 text-left hover:bg-[var(--paper-card-muted)]'}
                      aria-current={selected?.id === job.id ? 'true' : undefined}
                      onclick={() => (selectedId = job.id)}
                    >
                      <span class="min-w-0">
                        <span class="block truncate text-sm font-medium">{job.title || job.label}</span>
                        <span class="block text-xs text-surface-500 font-mono tabular-nums">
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
              {#if nextStepActions.length > 0}
                <div class="rounded-xl border border-emerald-300 bg-emerald-50/70 dark:border-emerald-800 dark:bg-emerald-950/30 p-3 flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span class="font-medium text-emerald-900 dark:text-emerald-200">Next step in workflow:</span>
                  <div class="flex flex-wrap gap-2">
                    {#each nextStepActions as act (act.href)}
                      <a href={act.href} class="btn-secondary btn-sm text-xs">{act.label} →</a>
                    {/each}
                  </div>
                </div>
              {/if}
              {#if kind === 'upscale' && selected.state === 'completed' && selectedBeforePath && selectedAfterPath}
                <ImageCompareSlider beforePath={selectedBeforePath} afterPath={selectedAfterPath} />
              {/if}
              <JobMonitor job={selected} onremoved={() => (selectedId = null)} />
            {/key}
          {:else}
            <div class="card card-body text-center text-surface-500 py-10">
              <p class="font-medium text-[var(--ink-primary)]">Run monitor</p>
              <p class="text-sm mt-1">
                Progress, logs, and interactive training charts appear here. You can switch pages while the job runs.
              </p>
            </div>
          {/if}
        </div>
      {/snippet}
    </SplitPane>
  {/if}
</div>
