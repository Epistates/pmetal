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
  import { capabilityChips, chipToneClass } from '#lib/capabilities-ui.js';
  import Field from './Field.svelte';

  interface Props {
    form: FormInfo;
    values: Record<string, string>;
    issues?: Record<string, string>;
    hidden?: string[];
    resolvedProfiles?: Record<string, ModelProfile | null>;
  }

  let {
    form,
    values = $bindable(),
    issues = {},
    hidden = [],
    resolvedProfiles = $bindable({}),
  }: Props = $props();

  let filter = $state('');
  let expandAll = $state(false);
  $effect(() => {
    if (Object.keys(issues).length) filter = '';
  });
  const uid = $derived(`spec-${form.key}`);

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
  const profileChips = $derived(capabilityChips(activeProfile));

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

  const compatibleModelsByField = $derived.by(() => {
    const out: Record<string, typeof modelsStore.models> = {};
    for (const f of modelFields) {
      out[f.name] = modelsStore.models.filter((m) => modelMatchesAccepts(m, f.accepts));
    }
    return out;
  });
  const datasetListId = $derived(`${uid}-datasets`);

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

  let fit = $state<ModelFitInfo | null>(null);
  let fitFor = '';
  let fitTimer: ReturnType<typeof setTimeout> | undefined;

  $effect(() => {
    const model = modelField ? values[modelField]?.trim() : '';
    clearTimeout(fitTimer);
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
        fit = null;
      }
    }, 500);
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

  function modifiedCount(fields: { name: string; default: string }[]): number {
    return fields.filter((f) => (values[f.name] ?? f.default) !== f.default).length;
  }

  const FIT_TEXT = { fits: 'Fits', tight: 'Tight', too_large: 'Too large' };
  const FIT_CLASS = { fits: 'badge-success', tight: 'badge-warning', too_large: 'badge-danger' };

  const trainFitPct = $derived(
    fit && fit.available_memory_gb > 0
      ? Math.min(100, Math.round((fit.training_memory_gb / fit.available_memory_gb) * 100))
      : 0,
  );
  const inferFitPct = $derived(
    fit && fit.available_memory_gb > 0
      ? Math.min(100, Math.round((fit.inference_memory_gb / fit.available_memory_gb) * 100))
      : 0,
  );

  function open(group: { required: boolean; fields: { name: string }[] }): boolean {
    return (
      expandAll ||
      group.required ||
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
    <button type="button" aria-pressed={expandAll} class="btn-secondary btn-sm shrink-0" onclick={() => (expandAll = !expandAll)}>
      {expandAll ? 'Essential' : 'Expand all'}
    </button>
    <button type="button" class="btn-ghost btn-sm shrink-0" onclick={reset}>Reset all</button>
  </div>

  {#if epichord}
    <div class="rounded-lg border border-teal-500/30 bg-[var(--teal-soft)] p-3 text-xs text-[var(--teal-soft-ink)]">
      {#if form.key === 'speak'}
        Choose a local Kokoro-82M snapshot. Enter a voice such as <code>af_heart</code> or use the model default. Speed ranges from 0.5 to 2.0.
      {:else}
        Choose a local Cohere Transcribe 2.0 snapshot. Use a language code such as <code>en</code> and select JSON for word times.
      {/if}
    </div>
  {/if}

  {#if activeProfile && activeProfile.category !== 'unknown'}
    <div class="rounded-xl border border-[var(--paper-border)] bg-[var(--paper-card-muted)]/70 p-3 space-y-2">
      <div class="flex flex-wrap items-center gap-1.5 text-xs">
        <span class="font-semibold text-[var(--ink-primary)]">{activeProfile.family}</span>
        <span class="badge-neutral uppercase text-[10px]">{activeProfile.category}</span>
        {#if activeProfile.weights}
          <span class="badge-neutral font-mono">{activeProfile.weights}</span>
        {/if}
        {#each profileChips as chip (chip.label)}
          <span class={chipToneClass(chip.tone)} title={chip.title}>{chip.label}</span>
        {/each}
        {#if activeProfile.capabilities.voices.length > 0}
          <span class="badge-neutral">{activeProfile.capabilities.voices.length} voices</span>
        {/if}
        {#if activeProfile.capabilities.dimension_divisor}
          <span class="badge-neutral">W/H ÷ {activeProfile.capabilities.dimension_divisor}</span>
        {/if}
        {#if activeProfile.capabilities.requires_image_cond}
          <span class="badge-warning">Needs image</span>
        {/if}
      </div>

      {#if fit?.unsupported}
        <p class="text-xs text-rose-700 dark:text-rose-400" role="alert">
          PMetal cannot run this model: {fit.unsupported}
        </p>
      {:else if fit}
        <div class="space-y-1.5 pt-1" aria-live="polite">
          <div class="flex flex-wrap items-center justify-between gap-2 text-[11px]">
            <div class="flex items-center gap-1.5">
              <span class={FIT_CLASS[fit.training_fit]}>Train: {FIT_TEXT[fit.training_fit]}</span>
              <span class={FIT_CLASS[fit.inference_fit]}>Infer: {FIT_TEXT[fit.inference_fit]}</span>
            </div>
            <span class="font-mono text-surface-500 tabular-nums">
              {fit.weights_gb.toFixed(1)} GB weights · {fit.available_memory_gb.toFixed(0)} GB GPU avail
            </span>
          </div>
          <div class="grid grid-cols-2 gap-2 text-[10.5px] font-mono text-surface-500">
            <div>
              <div class="flex justify-between mb-0.5">
                <span>Infer</span>
                <span>{fit.inference_memory_gb.toFixed(1)} GB ({inferFitPct}%)</span>
              </div>
              <div class="progress-bar h-1.5">
                <div
                  class="progress-bar-fill {fit.inference_fit === 'too_large' ? 'bg-rose-500' : fit.inference_fit === 'tight' ? 'bg-amber-500' : ''}"
                  style={`width: ${inferFitPct}%`}
                ></div>
              </div>
            </div>
            <div>
              <div class="flex justify-between mb-0.5">
                <span>Train</span>
                <span>{fit.training_memory_gb.toFixed(1)} GB ({trainFitPct}%)</span>
              </div>
              <div class="progress-bar h-1.5">
                <div
                  class="progress-bar-fill {fit.training_fit === 'too_large' ? 'bg-rose-500' : fit.training_fit === 'tight' ? 'bg-amber-500' : ''}"
                  style={`width: ${trainFitPct}%`}
                ></div>
              </div>
            </div>
          </div>
        </div>
      {/if}
    </div>
  {:else if fit}
    <div class="flex flex-wrap items-center gap-2 text-xs" aria-live="polite">
      <span class={FIT_CLASS[fit.training_fit]}>Train: {FIT_TEXT[fit.training_fit]}</span>
      <span class={FIT_CLASS[fit.inference_fit]}>Infer: {FIT_TEXT[fit.inference_fit]}</span>
      <span class="font-mono text-surface-500">
        {fit.weights_gb.toFixed(1)} GB · train ~{fit.training_memory_gb.toFixed(1)} GB / {fit.available_memory_gb.toFixed(0)} GB
      </span>
    </div>
  {/if}

  {#if peek}
    <div class="rounded-lg border border-[var(--paper-border)] bg-[var(--paper-card-muted)] px-3 py-2 text-xs text-surface-500" aria-live="polite">
      {peek.rows_sampled} rows sampled · avg ~{peek.avg_tokens_estimate} tok/row (max {peek.max_tokens_estimate}).
      {#if lengthField}
        <button type="button" class="underline font-medium text-[var(--teal-soft-ink)] ml-1" onclick={applyLength}>
          Use {peek.suggested_seq_len} for {form.fields.find((f) => f.name === lengthField)?.label}
        </button>
      {/if}
    </div>
  {:else if peekError}
    <p role="alert" class="text-xs text-rose-700 dark:text-rose-400">{peekError}</p>
  {/if}

  {#each shown as group (group.name)}
    {const modCount = $derived(modifiedCount(group.fields))}
    <details open={open(group)} class="rounded-xl border border-[var(--paper-border)] bg-[var(--paper-card)]">
      <summary class="flex cursor-pointer select-none items-center justify-between gap-2 px-4 py-2.5 text-sm font-semibold text-[var(--ink-primary)]">
        <span class="flex items-center gap-2">
          {group.name}
          {#if group.fields.some((f) => f.name in issues)}
            <span class="badge-danger">needs attention</span>
          {/if}
        </span>
        {#if modCount > 0}
          <span class="badge-primary font-mono text-[10.5px]">{modCount} modified</span>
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
