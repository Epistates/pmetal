import { beforeEach, describe, expect, mock, test } from 'bun:test';
import type { InferSpec } from './api';

const invoked: Array<{ cmd: string; args: unknown }> = [];
let mockHandler: (cmd: string, args: unknown) => unknown = () => undefined;

mock.module('@tauri-apps/api/core', () => ({
  invoke: async (cmd: string, args: unknown) => {
    invoked.push({ cmd, args });
    return mockHandler(cmd, args);
  },
  Channel: class MockChannel {
    onmessage: ((msg: unknown) => void) | null = null;
  },
  convertFileSrc: (path: string) => `asset://localhost/${path}`,
}));

mock.module('@tauri-apps/api/event', () => ({
  listen: async () => () => {},
}));

const api = await import('./api');

beforeEach(() => {
  invoked.length = 0;
  mockHandler = () => undefined;
});

describe('api error helpers', () => {
  test('errorMessage extracts strings, Errors, objects, and fallbacks', () => {
    expect(api.errorMessage('oops')).toBe('oops');
    expect(api.errorMessage(new Error('boom'))).toBe('boom');
    expect(api.errorMessage({ message: 'bad field' })).toBe('bad field');
    expect(api.errorMessage(42)).toBe('42');
  });

  test('issuesOf deduplicates first issue per field', () => {
    expect(
      api.issuesOf({
        message: 'invalid',
        issues: [
          { field: 'model', message: 'required' },
          { field: 'model', message: 'duplicate ignored' },
          { field: 'lr', message: 'too high' },
        ],
      }),
    ).toEqual({ model: 'required', lr: 'too high' });
    expect(api.issuesOf('not an object')).toEqual({});
  });
});

describe('api invoke wrappers', () => {
  test('startJob passes kind and field values', async () => {
    mockHandler = () => ({ id: 'job-1' });
    await api.startJob('train', { model: 'org/m', dataset: 'd.jsonl' });
    expect(invoked).toEqual([
      {
        cmd: 'start_job',
        args: { kind: 'train', values: { model: 'org/m', dataset: 'd.jsonl' } },
      },
    ]);
  });

  test('startChat normalizes empty tools list to null', async () => {
    await api.startChat({ model: 'org/m' } as InferSpec, [], 'sess-1', []);
    expect(invoked[0]).toEqual({
      cmd: 'start_chat',
      args: {
        spec: { model: 'org/m' },
        messages: [],
        sessionId: 'sess-1',
        enabledTools: null,
      },
    });
  });

  test('runSandboxedTool forwards tool name, arguments, and approval token', async () => {
    mockHandler = () => ({ tool: 'python', ok: true, content: '42' });
    const res = await api.runSandboxedTool('python', { code: 'print(42)' }, 'tok-123', true);
    expect(res.ok).toBe(true);
    expect(invoked[0]).toEqual({
      cmd: 'run_sandboxed_tool',
      args: {
        tool: 'python',
        arguments: { code: 'print(42)' },
        approvalToken: 'tok-123',
        approved: true,
      },
    });
  });
});
