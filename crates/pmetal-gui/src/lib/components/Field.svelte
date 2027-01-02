<script lang="ts">
  import type { CachedModel, FieldInfo, ModelProfile } from '#lib/api.js';
  import { allowAssetFile, assetUrl, pickDirectory, pickFile, errorMessage } from '#lib/api.js';
  import ModelCombobox from './ModelCombobox.svelte';

  interface Props {
    field: FieldInfo;
    value: string;
    error?: string;
    suggestions?: string[];
    dynamicOptions?: string[];
    compatibleModels?: CachedModel[];
    resolvedProfile?: ModelProfile | null;
    compatibilityWarning?: string | null;
    modelList?: string;
    datasetList?: string;
    onchange?: () => void;
  }

  let {
    field,
    value = $bindable(),
    error,
    suggestions,
    dynamicOptions,
    compatibleModels = [],
    resolvedProfile = null,
    compatibilityWarning,
    modelList: _modelList,
    datasetList,
    onchange,
  }: Props = $props();

  const id = $derived(`field-${field.name}`);
  const helpId = $derived(`${id}-help`);
  const errorId = $derived(`${id}-error`);
  const describedBy = $derived(
    [field.help ? helpId : '', error ? errorId : ''].filter(Boolean).join(' ') || undefined,
  );
  const input = $derived(field.input);
  const widget = $derived(field.widget ?? null);
  const isModified = $derived(value !== field.default);
  const useSegmented = $derived(
    input.type === 'choice' && input.options.length > 0 && input.options.length <= 4,
  );
  const canBrowse = $derived(
    input.type === 'path' ||
      input.type === 'dataset' ||
      input.type === 'model' ||
      widget === 'audio_file' ||
      widget === 'image_file' ||
      widget === 'video_file' ||
      widget === 'model_file_or_dir',
  );
  const allowsFilePicker = $derived(
    input.type !== 'model' || widget === 'model_file_or_dir',
  );
  const allowsFolderPicker = $derived(
    widget !== 'audio_file' && widget !== 'image_file' && widget !== 'video_file',
  );
  const listId = $derived(
    dynamicOptions?.length
      ? `${id}-dynamic`
      : suggestions?.length
        ? `${id}-suggestions`
        : input.type === 'dataset'
          ? datasetList
          : undefined,
  );

  let browseError = $state<string | null>(null);
  let mediaSrc = $state<string | null>(null);

  $effect(() => {
    const trimmed = value?.trim() ?? '';
    if (
      (widget === 'audio_file' || widget === 'image_file' || widget === 'video_file') &&
      trimmed.startsWith('/')
    ) {
      let cancelled = false;
      allowAssetFile(trimmed)
        .then(() => {
          if (!cancelled) mediaSrc = assetUrl(trimmed);
        })
        .catch(() => {
          if (!cancelled) mediaSrc = null;
        });
      return () => {
        cancelled = true;
      };
    } else {
      mediaSrc = null;
    }
  });

  function set(next: string) {
    value = next;
    onchange?.();
  }

  async function browse(kind: 'folder' | 'file') {
    browseError = null;
    try {
      const picked =
        kind === 'folder'
          ? await pickDirectory(`Choose ${field.label}`)
          : await pickFile(`Choose ${field.label}`);
      if (picked) set(picked);
    } catch (e) {
      browseError = errorMessage(e);
    }
  }
</script>

<div class="space-y-1.5">
  {#if input.type === 'toggle'}
    <label class="flex items-center justify-between gap-3 cursor-pointer py-1" for={id}>
      <span class="min-w-0">
        <span class="text-sm font-medium text-[var(--ink-primary)] inline-flex items-center gap-1.5">
          {field.label}
          {#if isModified}
            <span class="size-1.5 rounded-full bg-teal-600 dark:bg-teal-400" title="Modified from default" aria-hidden="true"></span>
          {/if}
        </span>
      </span>
      <span class="relative inline-flex items-center shrink-0">
        <input
          {id}
          type="checkbox"
          class="peer absolute inset-0 z-10 m-0 h-full w-full cursor-pointer opacity-0"
          checked={value === 'true'}
          aria-describedby={describedBy}
          onchange={(e) => set(e.currentTarget.checked ? 'true' : 'false')}
        />
        <span
          aria-hidden="true"
          class="pointer-events-none h-5 w-9 rounded-full border border-[var(--paper-border-strong)] bg-[var(--paper-card-muted)] transition-colors peer-checked:bg-[var(--teal-solid)] peer-checked:border-transparent peer-focus-visible:ring-2 peer-focus-visible:ring-[var(--teal-ring)]"
        ></span>
        <span
          aria-hidden="true"
          class="pointer-events-none absolute left-0.5 top-0.5 h-4 w-4 rounded-full bg-white shadow-sm transition-transform peer-checked:translate-x-4 dark:peer-checked:bg-[#06201d]"
        ></span>
      </span>
    </label>
  {:else}
    <div class="flex items-center justify-between gap-2">
      <label for={id} class="label mb-0 inline-flex items-center gap-1.5">
        <span>
          {field.label}{#if field.required}<span class="text-rose-600 dark:text-rose-400" aria-hidden="true"> *</span>{/if}
          {#if field.list}<span class="font-normal opacity-70"> (csv)</span>{/if}
        </span>
        {#if isModified}
          <span class="size-1.5 rounded-full bg-teal-600 dark:bg-teal-400" title="Modified from default" aria-hidden="true"></span>
        {/if}
      </label>
      {#if isModified && field.default !== undefined}
        <button
          type="button"
          class="text-[10.5px] text-surface-500 hover:text-[var(--teal-soft-ink)]"
          onclick={() => set(field.default)}
        >
          Reset
        </button>
      {/if}
    </div>

    {#if input.type === 'choice' && useSegmented}
      <div
        id={id}
        role="radiogroup"
        aria-label={field.label}
        aria-describedby={describedBy}
        class="inline-flex flex-wrap gap-1 rounded-lg border border-[var(--paper-border)] bg-[var(--paper-card-muted)] p-1 w-full"
      >
        {#if field.optional || !field.required}
          <button
            type="button"
            role="radio"
            aria-checked={value === ''}
            class="flex-1 min-w-[60px] rounded-md px-2.5 py-1 text-xs font-medium transition-colors {value === ''
              ? 'bg-[var(--paper-card)] text-[var(--ink-primary)] shadow-xs border border-[var(--paper-border)]'
              : 'text-surface-500 hover:text-[var(--ink-primary)]'}"
            onclick={() => set('')}
          >
            {field.default === '' ? 'default' : 'none'}
          </button>
        {/if}
        {#each input.options as option (option)}
          <button
            type="button"
            role="radio"
            aria-checked={value === option}
            class="flex-1 min-w-[60px] rounded-md px-2.5 py-1 text-xs font-medium transition-colors {value === option
              ? 'bg-[var(--teal-solid)] text-[var(--teal-on-solid)] shadow-xs'
              : 'text-surface-500 hover:text-[var(--ink-primary)]'}"
            onclick={() => set(option)}
          >
            {option}
          </button>
        {/each}
      </div>
    {:else if input.type === 'choice'}
      <select
        {id}
        class="input"
        {value}
        aria-describedby={describedBy}
        aria-invalid={error ? 'true' : undefined}
        aria-required={field.required || undefined}
        onchange={(e) => set(e.currentTarget.value)}
      >
        {#if field.optional || !field.required}
          <option value="">{field.default === '' ? '(default)' : '(none)'}</option>
        {/if}
        {#each input.options as option}
          <option value={option}>{option}</option>
        {/each}
      </select>
    {:else if input.type === 'readonly'}
      <p {id} class="text-sm text-surface-500 font-mono">{value || field.default}</p>
    {:else if widget === 'textarea'}
      <textarea
        {id}
        rows="4"
        class={['input font-sans', error && 'border-rose-500']}
        placeholder={field.optional && !field.default ? 'Optional' : undefined}
        {value}
        aria-describedby={describedBy}
        aria-invalid={error ? 'true' : undefined}
        aria-required={field.required || undefined}
        oninput={(e) => set(e.currentTarget.value)}
      ></textarea>
    {:else if input.type === 'model'}
      <div class="flex gap-2 items-start">
        <ModelCombobox
          {id}
          bind:value
          models={compatibleModels}
          activeProfile={resolvedProfile}
          error={Boolean(error)}
          required={field.required}
          {describedBy}
          onchange={() => onchange?.()}
        />
        {#if allowsFolderPicker}
          <button
            type="button"
            class="btn-secondary btn-sm shrink-0 py-2"
            onclick={() => browse('folder')}
            aria-label={`Choose a folder for ${field.label}`}
          >
            Folder
          </button>
        {/if}
        {#if allowsFilePicker}
          <button
            type="button"
            class="btn-secondary btn-sm shrink-0 py-2"
            onclick={() => browse('file')}
            aria-label={`Choose a file for ${field.label}`}
          >
            File
          </button>
        {/if}
      </div>
    {:else}
      <div class="flex gap-2">
        <input
          {id}
          class={['input', (input.type === 'number' || input.type === 'integer') && 'font-mono tabular-nums', error && 'border-rose-500']}
          type={input.type === 'number' || input.type === 'integer' ? 'number' : 'text'}
          step={input.type === 'integer' ? 1 : input.type === 'number' ? 'any' : undefined}
          min={input.type === 'number' || input.type === 'integer' ? (input.min ?? undefined) : undefined}
          max={input.type === 'number' || input.type === 'integer' ? (input.max ?? undefined) : undefined}
          list={listId}
          autocomplete="off"
          autocapitalize="off"
          spellcheck="false"
          placeholder={field.optional && !field.default ? 'Optional' : undefined}
          {value}
          aria-describedby={describedBy}
          aria-invalid={error ? 'true' : undefined}
          aria-required={field.required || undefined}
          oninput={(e) => set(e.currentTarget.value)}
        />
        {#if canBrowse}
          {#if allowsFolderPicker}
            <button type="button" class="btn-secondary btn-sm shrink-0" onclick={() => browse('folder')} aria-label={`Choose a folder for ${field.label}`}>
              Folder
            </button>
          {/if}
          {#if allowsFilePicker}
            <button type="button" class="btn-secondary btn-sm shrink-0" onclick={() => browse('file')} aria-label={`Choose a file for ${field.label}`}>
              File
            </button>
          {/if}
        {/if}
      </div>

      {#if dynamicOptions?.length}
        <datalist id={`${id}-dynamic`}>
          {#each dynamicOptions as opt}
            <option value={opt}></option>
          {/each}
        </datalist>
        <select
          class="input mt-1 text-xs"
          aria-label={`Available ${field.label} options`}
          value={dynamicOptions.includes(value) ? value : ''}
          onchange={(e) => {
            if (e.currentTarget.value) set(e.currentTarget.value);
          }}
        >
          <option value="">Choose from {dynamicOptions.length} supported options…</option>
          {#each dynamicOptions as opt}
            <option value={opt}>{opt}</option>
          {/each}
        </select>
      {/if}

      {#if suggestions?.length}
        <datalist id={`${id}-suggestions`}>
          {#each suggestions as suggestion}
            <option value={suggestion}></option>
          {/each}
        </datalist>
      {/if}

      {#if mediaSrc && widget === 'audio_file'}
        <audio controls src={mediaSrc} class="mt-2 w-full"></audio>
      {:else if mediaSrc && widget === 'image_file'}
        <img src={mediaSrc} alt={field.label} class="mt-2 max-h-40 rounded-lg border border-[var(--paper-border)] object-contain" />
      {:else if mediaSrc && widget === 'video_file'}
        <video controls muted playsinline src={mediaSrc} class="mt-2 max-h-44 rounded-lg bg-black"></video>
      {/if}
    {/if}
  {/if}

  {#if compatibilityWarning}
    <p role="alert" class="text-xs text-amber-700 dark:text-amber-400">{compatibilityWarning}</p>
  {:else if resolvedProfile?.category === 'refused'}
    <p role="alert" class="text-xs text-rose-700 dark:text-rose-400">
      {resolvedProfile.unsupported_reason ?? 'This model family is unsupported by PMetal.'}
    </p>
  {/if}
  {#if field.help}
    <p id={helpId} class="text-[11.5px] text-surface-500 leading-snug">{field.help}</p>
  {/if}
  {#if error}
    <p id={errorId} role="alert" class="text-xs text-rose-700 dark:text-rose-400">{error}</p>
  {/if}
  {#if browseError}
    <p role="alert" class="text-xs text-rose-700 dark:text-rose-400">{browseError}</p>
  {/if}
</div>
