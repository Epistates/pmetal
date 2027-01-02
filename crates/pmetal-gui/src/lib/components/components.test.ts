/**
 * The components, rendered on the server side of Svelte with real data shapes.
 * It does not run effects or events; it catches a template that cannot render
 * at all (a field read off something that is not there, a missing prop).
 */

import { beforeEach, describe, expect, mock, test } from 'bun:test';
import { render } from 'svelte/server';
import type { FieldInfo, FormInfo, JobView } from '../api';
import Field from './Field.svelte';
import SpecForm from './SpecForm.svelte';
import JobMonitor from './JobMonitor.svelte';
import LossChart from './LossChart.svelte';
import ConfirmDialog from './ConfirmDialog.svelte';
import ImageCompareSlider from './ImageCompareSlider.svelte';
import MemoryTelemetry from './MemoryTelemetry.svelte';
import WorkflowWizard from './WorkflowWizard.svelte';
import ChatHeaderBar from './chat/ChatHeaderBar.svelte';
import ChatComposer from './chat/ChatComposer.svelte';
import ModelCombobox from './ModelCombobox.svelte';
import SplitPane from './SplitPane.svelte';
import ToastHost from './ToastHost.svelte';
import ServeMetricsPanel from './ServeMetricsPanel.svelte';
import DoctorPanel from './DoctorPanel.svelte';
import DatasetWorkbench from './DatasetWorkbench.svelte';
import VerifyReportCard from './VerifyReportCard.svelte';
import { formsStore } from '../stores.svelte';

mock.module('$app/state', () => ({
  page: { url: new URL('http://localhost/train') },
}));

const { default: JobPage } = await import('./JobPage.svelte');

beforeEach(() => {
  formsStore.forms = [];
  formsStore.loaded = false;
});

function field(name: string, over: Partial<FieldInfo> = {}): FieldInfo {
  return {
    name,
    label: name,
    help: null,
    group: 'General',
    input: { type: 'text' },
    required: false,
    list: false,
    optional: false,
    default: '',
    accepts: null,
    widget: null,
    visible_when: null,
    ...over,
  };
}

const form: FormInfo = {
  key: 'train',
  label: 'Fine-tune',
  description: 'd',
  subcommand: 'train',
  fields: [
    field('model', { input: { type: 'model' }, required: true, label: 'Model' }),
    field('dataset', { input: { type: 'dataset' }, required: true, label: 'Dataset' }),
    field('epochs', { input: { type: 'integer', min: 1, max: 9 }, default: '3', label: 'Epochs', group: 'Training' }),
    field('learning_rate', { input: { type: 'number', min: 0, max: 1 }, default: '0.0002', label: 'Learning rate', group: 'Training' }),
    field('optimizer', { input: { type: 'choice', options: ['adamw', 'lion'] }, default: 'adamw', label: 'Optimizer', group: 'Training' }),
    field('dora', { input: { type: 'toggle' }, default: 'false', label: 'DoRA', group: 'LoRA' }),
    field('lora_targets', { list: true, optional: true, label: 'Targets', group: 'LoRA', help: 'Layer names' }),
  ],
};

const job: JobView = {
  id: 'j1',
  kind: 'train',
  label: 'Fine-tune',
  title: 'Qwen/Qwen3-0.6B',
  command: 'pmetal train --model Qwen/Qwen3-0.6B',
  state: 'running',
  error: null,
  exit_code: null,
  phase: null,
  step: 5,
  total_steps: 10,
  epoch: 1,
  total_epochs: 2,
  loss: 2.5,
  best_loss: 2.0,
  eval_loss: null,
  learning_rate: 0.0002,
  grad_norm: 0.9,
  tokens_per_second: 1234,
  progress: 0.5,
  eta_seconds: 60,
  started_at: '2026-03-18T21:45:00Z',
  finished_at: null,
  elapsed_seconds: 75,
  output: '/out/run',
  serve: null,
  result: null,
};

describe('Field', () => {
  test('labels its control and ties help and errors to it', () => {
    const { body } = render(Field, {
      props: { field: field('epochs', { label: 'Epochs', help: 'How many passes', required: true, input: { type: 'integer', min: 1, max: 9 } }), value: '3', error: 'must be at least 1' },
    });
    expect(body).toContain('for="field-epochs"');
    expect(body).toContain('id="field-epochs"');
    expect(body).toContain('aria-describedby="field-epochs-help field-epochs-error"');
    expect(body).toContain('aria-invalid="true"');
    expect(body).toContain('role="alert"');
    expect(body).toContain('min="1"');
    expect(body).toContain('max="9"');
  });

  test('a toggle is a checkbox that is checked when its text is true', () => {
    const on = render(Field, { props: { field: field('dora', { input: { type: 'toggle' } }), value: 'true' } }).body;
    const off = render(Field, { props: { field: field('dora', { input: { type: 'toggle' } }), value: 'false' } }).body;
    expect(on).toContain('type="checkbox"');
    expect(on).toMatch(/<input[^>]*\bchecked(?:=""|(?=\s|\/?>))/);
    expect(off).not.toMatch(/<input[^>]*\bchecked(?:=""|(?=\s|\/?>))/);
  });

  test('a choice renders segmented pills for <= 4 options and a select for > 4 options', () => {
    const pills = render(Field, {
      props: { field: field('optimizer', { input: { type: 'choice', options: ['adamw', 'lion'] }, required: true }), value: 'adamw' },
    }).body;
    expect(pills).toContain('role="radiogroup"');
    expect(pills).toContain('aria-checked="true"');
    expect(pills).toContain('adamw');
    expect(pills).toContain('lion');
    expect(pills).not.toContain('sgd');

    const select = render(Field, {
      props: { field: field('quant', { input: { type: 'choice', options: ['a', 'b', 'c', 'd', 'e'] }, required: true }), value: 'a' },
    }).body;
    expect(select).toContain('<select');
    expect(select).toContain('<option value="a"');
  });
});

describe('SpecForm', () => {
  test('shows every field of the form, grouped, with the groups that need input open', () => {
    const values = Object.fromEntries(form.fields.map((f) => [f.name, f.default]));
    const { body } = render(SpecForm, { props: { form, values } });
    for (const f of form.fields) expect(body).toContain(`id="field-${f.name}"`);
    for (const group of ['General', 'Training', 'LoRA']) expect(body).toContain(group);
    // The group with required fields starts open, the others folded.
    expect(body).toMatch(/<details open[^>]*>\s*<summary[^>]*>(?:(?!<\/summary>)[\s\S])*?General/);
    expect(body).not.toMatch(/<details open[^>]*>\s*<summary[^>]*>(?:(?!<\/summary>)[\s\S])*?Training/);
  });

  test('hides what it is told to, and marks a group with a problem', () => {
    const values = Object.fromEntries(form.fields.map((f) => [f.name, f.default]));
    const { body } = render(SpecForm, { props: { form, values, hidden: ['dora'], issues: { epochs: 'bad' } } });
    expect(body).not.toContain('id="field-dora"');
    expect(body).toContain('needs attention');
    expect(body).toMatch(/<details open[^>]*>\s*<summary[^>]*>(?:(?!<\/summary>)[\s\S])*?Training/);
  });
});

describe('JobMonitor', () => {
  test('shows progress, metrics and the output region of a running job', () => {
    const { body } = render(JobMonitor, { props: { job } });
    expect(body).toContain('role="progressbar"');
    expect(body).toContain('aria-valuenow="50"');
    expect(body).toContain('Stop');
    expect(body).toContain('2.5000');
    expect(body).toContain('role="log"');
    expect(body).toContain('/out/run');
  });

  test('a failed job says why and offers to remove it', () => {
    const { body } = render(JobMonitor, {
      props: { job: { ...job, state: 'failed', error: 'Error: model not found', exit_code: 2, progress: null } },
    });
    expect(body).toContain('This job failed (exit code 2)');
    expect(body).toContain('model not found');
    expect(body).toContain('Remove');
    expect(body).not.toContain('>Stop<');
  });

  test('a server shows where it listens once it answers', () => {
    const waiting = render(JobMonitor, { props: { job: { ...job, kind: 'serve', serve: { url: 'http://localhost:8080', reachable: false } } } }).body;
    const ready = render(JobMonitor, { props: { job: { ...job, kind: 'serve', serve: { url: 'http://localhost:8080', reachable: true } } } }).body;
    expect(waiting).toContain('Waiting for the server');
    expect(ready).toContain('Serving at http://localhost:8080');
  });
});

describe('LossChart and ConfirmDialog', () => {
  test('the chart describes itself for a screen reader', () => {
    const points = [3, 2.5, 2].map((loss, i) => ({ step: i + 1, loss, learning_rate: 0.1, tokens_per_second: 1 }));
    const { body } = render(LossChart, { props: { points } });
    expect(body).toContain('role="img"');
    expect(body).toContain('aria-label="Loss over 3 steps');
  });

  test('the dialog is a labelled modal', () => {
    const { body } = render(ConfirmDialog, {
      props: { open: false, title: 'Stop?', onconfirm() {}, oncancel() {}, children: (() => {}) as never },
    });
    expect(body).toContain('<dialog');
    expect(body).toContain('aria-labelledby="confirm-title"');
  });
});

describe('ImageCompareSlider and JobPage', () => {
  test('ImageCompareSlider renders its comparison card', () => {
    const { body } = render(ImageCompareSlider, {
      props: { beforePath: '/tmp/before.png', afterPath: '/tmp/after.png' },
    });
    expect(body).toContain('Before / After Comparison');
  });

  test('JobPage renders its loading state and full form once loaded', () => {
    const loading = render(JobPage, {
      props: { kind: 'train' },
    }).body;
    expect(loading).toContain('role="status"');
    expect(loading).toContain('Loading…');

    const prevForms = formsStore.forms;
    const prevLoaded = formsStore.loaded;
    try {
      formsStore.forms = [form];
      formsStore.loaded = true;
      const ready = render(JobPage, {
        props: { kind: 'train' },
      }).body;
      expect(ready).toContain('Fine-tune');
      expect(ready).toContain('Presets');
      expect(ready).toContain('Start fine-tune');
      expect(ready).toContain('Run monitor');
    } finally {
      formsStore.forms = prevForms;
      formsStore.loaded = prevLoaded;
    }
  });
});

describe('Guided workflow, telemetry, and chat subcomponents', () => {
  test('WorkflowWizard renders all 5 pipeline stages', () => {
    const { body } = render(WorkflowWizard);
    for (const stage of ['Dataset', 'Train', 'Evaluate', 'Fuse / GGUF', 'Chat']) {
      expect(body).toContain(stage);
    }
  });

  test('MemoryTelemetry renders live telemetry header and controls', () => {
    const { body } = render(MemoryTelemetry, { props: { compact: true } });
    expect(body).toContain('Unified memory');
    expect(body).toContain('Pause');
    expect(body).toContain('Refresh');
  });

  test('ChatHeaderBar and ChatComposer render cleanly', () => {
    const header = render(ChatHeaderBar, {
      props: {
        models: [],
        trainedAdapters: [],
        selectedModel: '',
        loraPath: '',
        loraCustomPath: false,
        maxTokens: 1024,
        showParams: false,
        showThinking: true,
        compareAb: false,
        enableWebSearch: false,
        enablePython: false,
        enableBash: false,
        toolApprovalMode: 'ask',
        autoTuneBadge: '',
        resolvedDefaults: null,
        onNormalizeMaxTokens() {},
        onClearChat() {},
      },
    }).body;
    expect(header).toContain('inf-model');
    expect(header).toContain('Params');

    const composer = render(ChatComposer, {
      props: {
        userInput: '',
        selectedModel: '',
        selectedProfile: null,
        incompatibleChatModel: false,
        compatibleCount: 0,
        nonChatCount: 0,
        hasMessages: false,
        attachedImageUrls: [],
        showVisionInput: true,
        inferenceStatus: 'idle',
        isGenerating: false,
        onAttachImage() {},
        onClearImages() {},
        onSend() {},
        onStop() {},
        onKeyDown() {},
      },
    }).body;
    expect(composer).toContain('inf-input');
    expect(composer).toContain('Send message');
  });
});

describe('Wave 1 shared components', () => {
  test('ModelCombobox, SplitPane, ToastHost, ServeMetricsPanel, DoctorPanel, DatasetWorkbench, VerifyReportCard render cleanly', () => {
    const combo = render(ModelCombobox, { props: { value: 'Qwen/Qwen3-0.6B', models: [] } }).body;
    expect(combo).toContain('role="combobox"');

    const split = render(SplitPane, {
      props: { primary: (() => {}) as never, secondary: (() => {}) as never },
    }).body;
    expect(split).toContain('role="separator"');

    const toast = render(ToastHost).body;
    expect(toast).toBeDefined();

    const metrics = render(ServeMetricsPanel, {
      props: {
        data: {
          port: 8080,
          status: 200,
          reachable: true,
          error: null,
          metrics: {
            total_requests: 12,
            in_flight_requests: 1,
            rolling_tokens_per_second: 84.5,
            ttft_p50_ms: 42,
            ttft_p95_ms: 90,
            ttft_p99_ms: 120,
            speculative_drafted_tokens: 100,
            speculative_accepted_tokens: 72,
            speculative_acceptance_rate: 0.72,
            continuous_batching: { enabled: true, active_slots: 2, max_slots: 8, queued_requests: 0 },
            prefix_cache: { hit_rate: 0.5, ram_hits: 5, ram_bytes: 1024, ssd_hits: 1, ssd_bytes: 2048 },
            memory: { phys_footprint_bytes: 2048, working_set_bytes: 8192 },
            recent_requests: [
              { id: 'req_1', status: 'completed', prompt_tokens: 100, cached_tokens: 50, completion_tokens: 40, ttft_ms: 40, total_ms: 500, tokens_per_second: 80, spec_drafted: 20, spec_accepted: 14 },
            ],
          },
        },
        loading: false,
        error: null,
      },
    }).body;
    expect(metrics).toContain('req_1');
    expect(metrics).toContain('84.5');
    expect(metrics).toContain('72.0%');

    const doctor = render(DoctorPanel).body;
    expect(doctor).toContain('Run doctor');

    const workbench = render(DatasetWorkbench).body;
    for (const label of ['Preview', 'Formats', 'Sample', 'Template', 'Analyze', 'Validate', 'Convert', 'Filter', 'Split']) {
      expect(workbench).toContain(label);
    }

    const verify = render(VerifyReportCard, {
      props: { report: { ok: true, num_shards: 2, shards: ['model-00001.safetensors'] } },
    }).body;
    expect(verify).toContain('Verified');
    expect(verify).toContain('model-00001.safetensors');
  });
});
