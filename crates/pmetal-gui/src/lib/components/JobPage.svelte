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
  let issues = $state<Record<string, string>>({});
  let formError = $state<string | null>(null);
  let submitting = $state(false);
  let selectedId = $state<string | null>(null);
  let activeRecipeId = $state<string | null>(null);
  let loadedKind = $state('');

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
    loadedKind = current.key;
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

  // Keep the native settings in the form when switching engines. Send only
  // Epichord controls so hidden values from a previous job cannot leak through.
  const nativeOnly = $derived(values.epichord !== 'true' ? [] :
    kind === 'transcribe' ? ['no_punctuation', 'prompt', 'aligner'] :
    kind === 'speak' ? ['language', 'instructions', 'reference', 'reference_text',
      'temperature', 'top_p', 'top_k', 'repetition_penalty', 'max_frames', 'text_input', 'seed'] : []);

  async function submit(e: Event) {
    e.preventDefault();
    if (!form || submitting || binaryError) return;
    submitting = true;
    formError = null;
    issues = {};
    try {
      const submitted = { ...values };
      for (const key of nativeOnly) delete submitted[key];
      const job = await jobsStore.start(kind, submitted as never);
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
      {#if formsStore.error}<button class="btn-secondary mt-3" onclick={() => formsStore.load()}>Reload forms</button>{/if}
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
                  Presets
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
          <!-- Field effects run before parent effects. Mount only after defaults,
               saved values and URL overrides are available. -->
          {#if loadedKind === form.key}
            <SpecForm {form} bind:values {issues} hidden={nativeOnly} />
          {/if}
        </div>
        <div class="card-footer space-y-3 sticky bottom-0 rounded-b-xl bg-white dark:bg-surface-800">
          {#if formError}
            <p role="alert" class="text-sm text-red-600 dark:text-red-400">{formError}</p>
          {/if}
          <button type="submit" class="btn-primary w-full" disabled={loadedKind !== form.key || submitting || !!binaryError}>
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
            {#if nextStepActions.length > 0}
              <div class="rounded-lg border border-emerald-300 bg-emerald-50/60 dark:border-emerald-700/60 dark:bg-emerald-950/30 p-3 flex flex-wrap items-center justify-between gap-2 text-xs">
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
          <div class="card card-body text-center text-surface-500">
            <p class="font-medium text-surface-700 dark:text-surface-300">Run monitor</p>
            <p class="text-sm mt-1">
              Progress, logs and results will appear here. You can switch pages while the job runs.
            </p>
          </div>
        {/if}
      </div>
    </div>
  {/if}
</div>
