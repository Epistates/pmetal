import { beforeEach, describe, expect, mock, test } from 'bun:test';
import type { JobView, StepPage, StepPoint } from './api';

type Handler = (cmd: string, args: Record<string, unknown>) => unknown | Promise<unknown>;
let mockHandler: Handler = () => undefined;

mock.module('@tauri-apps/api/core', () => ({
  invoke: async (cmd: string, args: Record<string, unknown>) => mockHandler(cmd, args),
  Channel: class MockChannel {
    onmessage: ((msg: unknown) => void) | null = null;
  },
  convertFileSrc: (path: string) => `asset://localhost/${path}`,
}));

mock.module('@tauri-apps/api/event', () => ({
  listen: async () => () => {},
}));

const { jobsStore } = await import('./jobs.svelte');

function makeJob(overrides: Partial<JobView> = {}): JobView {
  return {
    id: 'job-1',
    kind: 'train',
    label: 'Fine-tune',
    title: 'Qwen/Qwen3-0.6B',
    command: 'pmetal train --model Qwen/Qwen3-0.6B',
    state: 'running',
    error: null,
    exit_code: null,
    phase: null,
    step: 0,
    total_steps: 100,
    epoch: 0,
    total_epochs: 1,
    loss: null,
    best_loss: null,
    eval_loss: null,
    learning_rate: 1e-4,
    grad_norm: null,
    tokens_per_second: null,
    progress: 0,
    eta_seconds: null,
    started_at: '2026-04-01T00:00:00Z',
    finished_at: null,
    elapsed_seconds: 1,
    output: '/tmp/out',
    serve: null,
    result: null,
    ...overrides,
  };
}

function point(step: number, loss = 2.0): StepPoint {
  return { step, loss, learning_rate: 1e-4, tokens_per_second: 1000 };
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (err: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

beforeEach(async () => {
  mockHandler = () => undefined;
  jobsStore.jobs = [];
  jobsStore.loaded = false;
  jobsStore.error = null;
  for (const id of Object.keys(jobsStore.steps)) {
    await jobsStore.forget(id);
  }
  for (const id of Object.keys(jobsStore.logs)) {
    delete jobsStore.logs[id];
  }
});

describe('JobsStore step caching', () => {
  test('accumulates steps incrementally across upserts without resetting', async () => {
    const calls: Array<{ jobId: string; since: number | null }> = [];
    const allSteps = [point(1, 3.0), point(2, 2.5), point(3, 2.0)];

    mockHandler = (cmd, args) => {
      if (cmd === 'job_steps') {
        const since = (args.since as number | null) ?? 0;
        calls.push({ jobId: args.jobId as string, since });
        const page: StepPage = {
          steps: allSteps.slice(since),
          next_since: allSteps.length,
        };
        return page;
      }
      return undefined;
    };

    jobsStore.upsert(makeJob({ id: 'j1', step: 1 }));
    await jobsStore.loadSteps('j1');
    expect(jobsStore.steps['j1']).toEqual(allSteps);
    expect(calls).toEqual([{ jobId: 'j1', since: 0 }]);

    allSteps.push(point(4, 1.8));
    jobsStore.upsert(makeJob({ id: 'j1', step: 4, loss: 1.8 }));
    await Promise.resolve();
    await Promise.resolve();

    expect(jobsStore.steps['j1']).toEqual(allSteps);
    expect(calls).toEqual([
      { jobId: 'j1', since: 0 },
      { jobId: 'j1', since: 3 },
    ]);
  });

  test('release preserves cached steps and re-entry resumes from next_since without duplicates', async () => {
    const calls: number[] = [];
    const backendSteps = [point(1, 3.0), point(2, 2.5)];

    mockHandler = (cmd, args) => {
      if (cmd === 'job_steps') {
        const since = (args.since as number | null) ?? 0;
        calls.push(since);
        return {
          steps: backendSteps.slice(since),
          next_since: backendSteps.length,
        } satisfies StepPage;
      }
      return undefined;
    };

    jobsStore.upsert(makeJob({ id: 'j2', step: 2 }));
    await jobsStore.loadSteps('j2');
    expect(jobsStore.steps['j2']).toHaveLength(2);

    // Leaving the monitor releases logs and stops active polling, but keeps cached steps.
    jobsStore.release('j2');
    expect(jobsStore.steps['j2']).toEqual([point(1, 3.0), point(2, 2.5)]);

    // Updates while away do not poll steps.
    backendSteps.push(point(3, 2.1));
    jobsStore.upsert(makeJob({ id: 'j2', step: 3 }));
    await Promise.resolve();
    expect(calls).toEqual([0]);

    // Returning to the job fetches only steps after the cached cursor, with no duplicates.
    await jobsStore.loadSteps('j2');
    expect(calls).toEqual([0, 2]);
    expect(jobsStore.steps['j2']).toEqual([point(1, 3.0), point(2, 2.5), point(3, 2.1)]);
  });

  test('queues a follow-up fetch when an upsert arrives while pullSteps is in flight', async () => {
    const firstFetch = deferred<StepPage>();
    const calls: number[] = [];

    mockHandler = (cmd, args) => {
      if (cmd === 'job_steps') {
        const since = (args.since as number | null) ?? 0;
        calls.push(since);
        if (calls.length === 1) return firstFetch.promise;
        return {
          steps: [point(2, 2.2)],
          next_since: 2,
        } satisfies StepPage;
      }
      return undefined;
    };

    jobsStore.upsert(makeJob({ id: 'j3', step: 1 }));
    const loadPromise = jobsStore.loadSteps('j3');

    // Step 2 arrives before the initial since=0 fetch resolves.
    jobsStore.upsert(makeJob({ id: 'j3', step: 2 }));

    firstFetch.resolve({ steps: [point(1, 3.0)], next_since: 1 });
    await loadPromise;

    expect(calls).toEqual([0, 1]);
    expect(jobsStore.steps['j3']).toEqual([point(1, 3.0), point(2, 2.2)]);
  });

  test('forget cancels in-flight step updates and clears cached steps', async () => {
    const pending = deferred<StepPage>();

    mockHandler = (cmd) => {
      if (cmd === 'job_steps') return pending.promise;
      return undefined;
    };

    jobsStore.upsert(makeJob({ id: 'j4', step: 1 }));
    const loadPromise = jobsStore.loadSteps('j4');

    await jobsStore.forget('j4');
    pending.resolve({ steps: [point(1, 3.0)], next_since: 1 });
    await loadPromise;

    expect(jobsStore.steps['j4']).toBeUndefined();
  });
});
