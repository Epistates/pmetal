<script lang="ts">
  import type { DatasetPeek, FormInfo, ModelFitInfo, ModelProfile } from '#lib/api.js';
  import { getModelFit, peekDatasetColumns, errorMessage } from '#lib/api.js';
  import { datasetsStore, modelProfilesStore, modelsStore } from '#lib/stores.svelte.js';
  import {
    defaultsOf,
    evaluateVisibleWhen,
    groupsOf,
    isColumnField,
    isLocalPath,
    looksLikeHubId,
    matchesFilter,
    modelMatchesAccepts,
    seqLenField,
  } from '#lib/forms.js';
  import Field from './Field.svelte';

  interface Props {
    form: FormInfo;
    /** The text of every field, by name. */
    values: Record<string, string>;
    /** What is wrong with a field, by name. */
    issues?: Record<string, string>;
    /** Fields not to show; they keep the spec's own value. */
    hidden?: string[];
  }

  let { form, values = $bindable(), issues = {}, hidden = [] }: Props = $props();

  let filter = $state('');
  let expandAll = $state(false);
  $effect(() => {
    if (Object.keys(issues).length) filter = '';
  });
  const uid = $derived(`spec-${form.key}`);

  // ── Resolved profiles for all model fields in this form ───────────────────
  let resolvedProfiles = $state<Record<string, ModelProfile | null>>({});
  let profileTimers = new Map<string, ReturnType<typeof setTimeout>>();

  const modelFields = $derived(form.fields.filter((f) => f.input.type === 'model'));
  const modelField = $derived(modelFields[0]?.name);

  $effect(() => {
    for (const f of modelFields) {
      const refVal = (values[f.name] ?? '').trim();
      const cached = modelProfilesStore.get(refVal);
      if (cached) {
        if (resolvedProfiles[f.name] !== cached) {
          resolvedProfiles = { ...resolvedProfiles, [f.name]: cached };
        }
        continue;
      }
      if (!refVal || !(isLocalPath(refVal) || looksLikeHubId(refVal))) {
        if (resolvedProfiles[f.name]) {
          resolvedProfiles = { ...resolvedProfiles, [f.name]: null };
        }
        continue;
      }
      const prevTimer = profileTimers.get(f.name);
      if (prevTimer) clearTimeout(prevTimer);
      profileTimers.set(
        f.name,
        setTimeout(() => {
          void modelProfilesStore.resolve(refVal).then((profile) => {
            if ((values[f.name] ?? '').trim() === refVal) {
              resolvedProfiles = { ...resolvedProfiles, [f.name]: profile };
            }
          });
        }, 250),
      );
    }
    return () => {
      for (const timer of profileTimers.values()) clearTimeout(timer);
      profileTimers.clear();
    };
  });

  const activeProfile = $derived(
    (modelField ? resolvedProfiles[modelField] : null) ??
      resolvedProfiles.target ??
      resolvedProfiles.student ??
      null,
  );

  const epichord = $derived(values.epichord === 'true' && (form.key === 'speak' || form.key === 'transcribe'));

  const visibleHidden = $derived.by(() => {
    const out = new Set(hidden);
    for (const f of form.fields) {
      if (f.visible_when && !evaluateVisibleWhen(f.visible_when, values, resolvedProfiles)) {
        out.add(f.name);
      }
    }
    return [...out];
  });

  const groups = $derived(groupsOf(form, visibleHidden));

  // Fields that name a model or a dataset on this Mac are offered as the
  // person types, filtered by each model field's `accepts` compatibility tag.
  const compatibleModelsByField = $derived.by(() => {
    const out: Record<string, typeof modelsStore.models> = {};
    for (const f of modelFields) {
      out[f.name] = modelsStore.models.filter((m) => modelMatchesAccepts(m, f.accepts));
    }
    return out;
  });
  const datasetListId = $derived(`${uid}-datasets`);

  // ── What is known about the dataset chosen ────────────────────────────────
  const datasetField = $derived(form.fields.find((f) => f.input.type === 'dataset')?.name);
  let peek = $state<DatasetPeek | null>(null);
  let peekError = $state<string | null>(null);
  let peeked = '';
  let peekTimer: ReturnType<typeof setTimeout> | undefined;

  $effect(() => {
    const path = datasetField ? values[datasetField]?.trim() : '';
    clearTimeout(peekTimer);
    if (!path || !isLocalPath(path)) {
      peek = null;
      peekError = null;
      peeked = '';
      return;
    }
    if (path === peeked) return;
    peekTimer = setTimeout(async () => {
      peeked = path;
      try {
        peek = await peekDatasetColumns(path);
        peekError = null;
      } catch (e) {
        peek = null;
        peekError = errorMessage(e);
      }
    }, 400);
    return () => clearTimeout(peekTimer);
  });

  const columnSuggestions = $derived(peek?.columns ?? []);
  const lengthField = $derived(seqLenField(form));

  // ── How the model chosen would run ────────────────────────────────────────
  let fit = $state<ModelFitInfo | null>(null);
  let fitFor = '';
  let fitTimer: ReturnType<typeof setTimeout> | undefined;

  $effect(() => {
    const model = modelField ? values[modelField]?.trim() : '';
    clearTimeout(fitTimer);
    // A model on this Mac, or something shaped like a Hub id: not every
    // keystroke on the way to one is worth a request.
    if (!model || !(isLocalPath(model) || looksLikeHubId(model) || modelsStore.byReference(model))) {
      fit = null;
      fitFor = '';
      return;
    }
    if (model === fitFor) return;
    fitTimer = setTimeout(async () => {
      fitFor = model;
      try {
        fit = await getModelFit(model);
      } catch {
        // A name that is not a model (yet) has no fit to show.
        fit = null;
      }
    }, 600);
    return () => clearTimeout(fitTimer);
  });

  function applyLength() {
    if (peek && lengthField) values[lengthField] = String(peek.suggested_seq_len);
  }

  function reset() {
    Object.assign(values, defaultsOf(form));
  }

  function compatibilityWarningFor(fieldName: string, accepts: string | null | undefined): string | null {
    const p = resolvedProfiles[fieldName];
    if (!p || !accepts || p.category === 'unknown' || p.category === 'refused') return null;
    if (!modelMatchesAccepts(p, accepts)) {
      return `${p.family} (${p.category}) is not compatible with this field (requires ${accepts}).`;
    }
    return null;
  }

  function dynamicOptionsFor(fieldName: string): string[] | undefined {
    if (epichord && (fieldName === 'voice' || fieldName === 'language')) return undefined;
    if (!activeProfile) return undefined;
    if (fieldName === 'voice' && activeProfile.capabilities.voices.length > 0) {
      return activeProfile.capabilities.voices;
    }
    if (fieldName === 'language' && activeProfile.capabilities.languages.length > 0) {
      return activeProfile.capabilities.languages;
    }
    return undefined;
  }

  const FIT_TEXT = { fits: 'Fits in memory', tight: 'A tight fit', too_large: 'Too large for this Mac' };
  const FIT_CLASS = { fits: 'badge-success', tight: 'badge-warning', too_large: 'badge-danger' };

  function open(group: { required: boolean; fields: { name: string }[] }): boolean {
    return (
      expandAll || group.required ||
      filter.trim() !== '' ||
      group.fields.some((f) => f.name in issues)
    );
  }

  const shown = $derived(
    groups
      .map((g) => ({ ...g, fields: g.fields.filter((f) => matchesFilter(f, filter)) }))
      .filter((g) => g.fields.length > 0),
  );
</script>

{#each modelFields as mf (mf.name)}
  <datalist id={`${uid}-models-${mf.name}`}>
    {#each compatibleModelsByField[mf.name] ?? [] as model (model.reference)}
      <option value={model.reference}>{model.id} ({model.size_formatted})</option>
    {/each}
  </datalist>
{/each}
<datalist id={datasetListId}>
  {#each datasetsStore.cached as dataset}
    <option value={dataset.path}>{dataset.name} ({dataset.size_formatted})</option>
  {/each}
</datalist>

<div class="space-y-4">
  <div class="flex items-center gap-2">
    <label for={`${uid}-filter`} class="sr-only">Find an option</label>
    <input
      id={`${uid}-filter`}
      class="input text-sm"
      type="search"
      placeholder="Find an option…"
      bind:value={filter}
    />
    <button type="button" aria-pressed={expandAll} class="btn-secondary btn-sm shrink-0" onclick={() => expandAll = !expandAll}>
      {expandAll ? 'Essential groups' : 'Expand all'}
    </button>
    <button type="button" class="btn-ghost btn-sm shrink-0" onclick={reset}>Reset all</button>
  </div>

  {#if epichord}
    <div class="rounded-lg bg-primary-50 p-3 text-sm text-primary-800 dark:bg-primary-950 dark:text-primary-200">
      {#if form.key === 'speak'}
        Choose a local Kokoro-82M snapshot. Enter a voice such as <code>af_heart</code> or use the model default. Speed ranges from 0.5 to 2.0.
      {:else}
        Choose a local Cohere Transcribe 2.0 snapshot. Use a language code such as <code>en</code> and select JSON for word times.
      {/if}
    </div>
  {/if}

  {#if activeProfile && activeProfile.category !== 'unknown'}
    <div class="flex flex-wrap items-center gap-1.5 rounded-lg border border-surface-200 dark:border-surface-700 bg-surface-50 dark:bg-surface-800/60 px-3 py-2 text-xs">
      <span class="font-semibold text-surface-800 dark:text-surface-100">{activeProfile.family}</span>
      <span class="badge-neutral uppercase tracking-wide text-[10px]">{activeProfile.category}</span>
      {#if activeProfile.weights}
        <span class="badge-neutral">{activeProfile.weights}</span>
      {/if}
      {#if activeProfile.quantized}
        <span class="badge-warning">Quantized</span>
      {/if}
      {#if activeProfile.capabilities.takes_speed}
        <span class="badge-success">Speed</span>
      {/if}
      {#if activeProfile.capabilities.takes_reference}
        <span class="badge-success">Voice Clone</span>
      {/if}
      {#if activeProfile.capabilities.takes_instructions}
        <span class="badge-success">Style Prompt</span>
      {/if}
      {#if activeProfile.capabilities.voices.length > 0}
        <span class="badge-neutral">{activeProfile.capabilities.voices.length} voices</span>
      {/if}
      {#if activeProfile.capabilities.dimension_divisor === 32}
        <span class="badge-neutral">Width/Height ÷ 32</span>
      {:else if activeProfile.capabilities.dimension_divisor === 16}
        <span class="badge-neutral">Width/Height ÷ 16</span>
      {/if}
      {#if activeProfile.capabilities.requires_image_cond}
        <span class="badge-warning">Requires conditioning image</span>
      {/if}
    </div>
  {/if}

  {#if fit?.unsupported}
    <p class="text-sm text-red-600 dark:text-red-400" role="alert">
      pmetal cannot run this model: {fit.unsupported}
    </p>
  {/if}

  {#if fit}
    <div class="flex flex-wrap items-center gap-2 text-sm" aria-live="polite">
      <span class={FIT_CLASS[fit.training_fit]}>Training: {FIT_TEXT[fit.training_fit]}</span>
      <span class={FIT_CLASS[fit.inference_fit]}>Inference: {FIT_TEXT[fit.inference_fit]}</span>
      <span class="text-xs text-surface-500">
        weights {fit.weights_gb.toFixed(1)} GB · training about {fit.training_memory_gb.toFixed(1)} GB of
        {fit.available_memory_gb.toFixed(0)} GB available
      </span>
    </div>
  {/if}

  {#if peek}
    <div
      class="rounded-lg bg-surface-100 dark:bg-surface-700/50 p-3 text-xs text-surface-600 dark:text-surface-300"
      aria-live="polite"
    >
      {peek.rows_sampled} rows sampled · about {peek.avg_tokens_estimate} tokens a row on average, up to
      {peek.max_tokens_estimate}.
      {#if lengthField}
        <button type="button" class="underline ml-1" onclick={applyLength}>
          Use {peek.suggested_seq_len} for {form.fields.find((f) => f.name === lengthField)?.label}
        </button>
      {/if}
    </div>
  {:else if peekError}
    <p role="alert" class="text-xs text-red-600 dark:text-red-400">{peekError}</p>
  {/if}

  {#each shown as group (group.name)}
    <details open={open(group)} class="rounded-lg border border-surface-200 dark:border-surface-700">
      <summary
        class="cursor-pointer select-none px-4 py-2 text-sm font-semibold text-surface-700 dark:text-surface-200"
      >
        {group.name}
        {#if group.fields.some((f) => f.name in issues)}
          <span class="badge-danger ml-2">needs attention</span>
        {/if}
      </summary>
      <div class="grid grid-cols-1 gap-4 p-4 md:grid-cols-2">
        {#each group.fields as field (field.name)}
          <div
            class={field.input.type === 'model' ||
            field.input.type === 'dataset' ||
            field.input.type === 'path' ||
            field.widget === 'textarea' ||
            field.widget === 'audio_file' ||
            field.widget === 'image_file' ||
            field.widget === 'video_file'
              ? 'md:col-span-2'
              : ''}
          >
            <Field
              {field}
              bind:value={values[field.name]}
              error={issues[field.name]}
              suggestions={isColumnField(field.name) ? columnSuggestions : undefined}
              dynamicOptions={dynamicOptionsFor(field.name)}
              compatibleModels={field.input.type === 'model' ? compatibleModelsByField[field.name] : undefined}
              resolvedProfile={field.input.type === 'model' ? resolvedProfiles[field.name] : undefined}
              compatibilityWarning={field.input.type === 'model' ? compatibilityWarningFor(field.name, field.accepts) : undefined}
              modelList={field.input.type === 'model' ? `${uid}-models-${field.name}` : undefined}
              datasetList={datasetListId}
            />
          </div>
        {/each}
      </div>
    </details>
  {:else}
    <p class="text-sm text-surface-500">No option matches “{filter}”.</p>
  {/each}
</div>
