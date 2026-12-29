<script lang="ts">
  import { datasetsStore, modelsStore } from '#lib/stores.svelte.js';
  import { jobsStore } from '#lib/jobs.svelte.js';
  import { modelMatchesAccepts } from '#lib/forms.js';

  interface WizardStep {
    id: string;
    step: number;
    label: string;
    summary: string;
    href: string;
    done: boolean;
  }

  let selectedModel = $state('');
  let selectedDataset = $state('');

  const chatModels = $derived(
    modelsStore.models.filter((m) => modelMatchesAccepts(m, 'any_chat')),
  );
  const completedTrain = $derived(
    jobsStore.jobs.find((j) => j.kind === 'train' && j.state === 'completed'),
  );
  const completedEval = $derived(
    jobsStore.jobs.find((j) => j.kind === 'eval' && j.state === 'completed'),
  );
  const completedExport = $derived(
    jobsStore.jobs.find(
      (j) => (j.kind === 'fuse' || j.kind === 'quantize') && j.state === 'completed',
    ),
  );

  function withQuery(path: string, params: Record<string, string | undefined>): string {
    const q = new URLSearchParams();
    for (const [k, v] of Object.entries(params)) {
      if (v && v.trim()) q.set(k, v.trim());
    }
    const qs = q.toString();
    return qs ? `${path}?${qs}` : path;
  }

  const adapterOut = $derived(completedTrain?.result?.output_path ?? completedTrain?.output ?? '');
  const exportOut = $derived(completedExport?.result?.output_path ?? completedExport?.output ?? '');

  const steps = $derived<WizardStep[]>([
    {
      id: 'dataset',
      step: 1,
      label: 'Dataset',
      summary: 'Pick a cached JSONL or build one from docs.',
      href: '/datasets',
      done: datasetsStore.cached.length > 0 || !!selectedDataset,
    },
    {
      id: 'train',
      step: 2,
      label: 'Train',
      summary: 'Fine-tune with Auto-Fit LoRA or QLoRA recipe.',
      href: withQuery('/run/train', { model: selectedModel, dataset: selectedDataset }),
      done: !!completedTrain,
    },
    {
      id: 'eval',
      step: 3,
      label: 'Evaluate',
      summary: 'Check perplexity and regression metrics.',
      href: withQuery('/run/eval', {
        model: selectedModel || completedTrain?.title,
        lora: adapterOut || undefined,
      }),
      done: !!completedEval,
    },
    {
      id: 'export',
      step: 4,
      label: 'Fuse / GGUF',
      summary: 'Merge adapter or quantize for deployment.',
      href: adapterOut
        ? withQuery('/run/fuse', { model: selectedModel || completedTrain?.title, lora: adapterOut })
        : withQuery('/run/quantize', { model: selectedModel || completedTrain?.title }),
      done: !!completedExport,
    },
    {
      id: 'chat',
      step: 5,
      label: 'Chat',
      summary: 'Test warm multi-turn replies & A/B compare.',
      href: withQuery('/inference', {
        model: exportOut || selectedModel || completedTrain?.title,
        lora: !exportOut && adapterOut ? adapterOut : undefined,
      }),
      done: false,
    },
  ]);
</script>

<section class="card" aria-label="Guided fine-tuning workflow">
  <div class="card-header flex flex-wrap items-center justify-between gap-3">
    <div>
      <h2 class="font-semibold">Guided workflow</h2>
      <p class="text-xs text-surface-500">Dataset → Train → Eval → Fuse/GGUF → Chat</p>
    </div>
    <div class="flex flex-wrap gap-2">
      <label for="wiz-model" class="sr-only">Workflow model</label>
      <select id="wiz-model" class="input text-xs py-1 max-w-[200px]" bind:value={selectedModel}>
        <option value="">Choose model…</option>
        {#each chatModels as m (m.reference)}
          <option value={m.reference}>{m.id.split('/').pop()}</option>
        {/each}
      </select>
      <label for="wiz-dataset" class="sr-only">Workflow dataset</label>
      <select id="wiz-dataset" class="input text-xs py-1 max-w-[200px]" bind:value={selectedDataset}>
        <option value="">Choose dataset…</option>
        {#each datasetsStore.cached as ds (ds.path)}
          <option value={ds.path}>{ds.name}</option>
        {/each}
      </select>
    </div>
  </div>
  <div class="card-body">
    <ol class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
      {#each steps as s (s.id)}
        <li>
          <a
            href={s.href}
            class="flex flex-col h-full rounded-lg border p-3 transition-colors {s.done
              ? 'border-emerald-300 bg-emerald-50/40 dark:border-emerald-700/60 dark:bg-emerald-950/20'
              : 'border-surface-200 dark:border-surface-700 hover:border-primary-400'}"
          >
            <div class="flex items-center justify-between text-xs mb-1.5">
              <span class="font-mono text-surface-500">Step {s.step}</span>
              {#if s.done}
                <span class="badge-success text-[10px]">Ready</span>
              {/if}
            </div>
            <strong class="text-sm font-semibold">{s.label}</strong>
            <span class="text-xs text-surface-500 mt-1">{s.summary}</span>
          </a>
        </li>
      {/each}
    </ol>
  </div>
</section>
